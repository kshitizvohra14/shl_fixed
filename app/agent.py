"""
Agent module — orchestrates the conversation loop:
  1. Guardrail check
  2. Semantic retrieval from SHL catalog
  3. LLM call (Google Gemini) with conversation history + catalog context
  4. JSON response parsing + recommendation assembly

All LLM output is structured JSON so the agent's behaviour is deterministic
and schema-compliant regardless of conversation twists.
"""

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

import google.generativeai as genai
from dotenv import load_dotenv

from app.guardrails import check_message
from app.prompts import SYSTEM_PROMPT
from app.retrieval import search_assessments, get_by_name, get_catalog_names

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
_MODEL = "gemini-2.5-flash"          # fast, free-tier friendly, great JSON output
_MAX_TOKENS = 1500                   # needs to be large enough for full JSON with 1-10 recommendations
_TEMPERATURE = 0.15                  # Low temp for consistent JSON output
_client = genai.GenerativeModel(
    model_name=_MODEL,
    generation_config=genai.GenerationConfig(
        temperature=_TEMPERATURE,
        max_output_tokens=_MAX_TOKENS,
    ),
)

# The evaluator caps each /chat call at 30s. We give ourselves a hard internal
# budget well under that so we can always return a schema-valid fallback
# instead of letting the request hang until the evaluator's own timeout fires.
_LLM_TIMEOUT_SECONDS = 18.0
_LLM_RETRY_TIMEOUT_SECONDS = 18.0  # bumped: retry call deserves same budget as first attempt
_executor = ThreadPoolExecutor(max_workers=8)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_conversation(messages: list[dict]) -> str:
    """Format message history as a readable string for context building."""
    lines = []
    for m in messages:
        role = m.get("role", "user").capitalize()
        content = m.get("content", "").strip()
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _build_search_query(messages: list[dict]) -> str:
    """Build a focused search query from the conversation."""
    # Use last 4 messages (sufficient context, avoids noise from early turns)
    recent = messages[-4:]
    return " ".join(m.get("content", "") for m in recent)


def _call_gemini(full_prompt: str) -> str:
    """Blocking call to Gemini. Run inside the executor so it can be timed out."""
    response = _client.generate_content(full_prompt)
    return response.text.strip()


def _call_llm_with_timeout(full_prompt: str) -> str | None:
    """
    Call Gemini with a hard timeout so a slow/rate-limited call never eats the
    evaluator's 60s budget. On a 429 rate-limit error, honours the API's
    retry-after hint (sleeping up to 20s) before the second attempt.
    Returns None if both attempts fail.
    """
    for attempt, budget in enumerate((_LLM_TIMEOUT_SECONDS, _LLM_RETRY_TIMEOUT_SECONDS)):
        t0 = time.monotonic()
        future = _executor.submit(_call_gemini, full_prompt)
        try:
            return future.result(timeout=budget)
        except FutureTimeoutError:
            logger.warning(
                "Gemini call timed out after %.1fs (attempt %d)", time.monotonic() - t0, attempt + 1
            )
            future.cancel()
        except Exception as e:
            err_str = str(e)
            logger.error("Gemini API error on attempt %d: %s", attempt + 1, e)
            # On a 429 rate-limit, honour the API's retry-after before the next attempt
            if attempt == 0 and ("429" in err_str or "ResourceExhausted" in type(e).__name__):
                delay_match = re.search(r"retry in (\d+(?:\.\d+)?)", err_str)
                wait = float(delay_match.group(1)) if delay_match else 12.0
                wait = min(wait + 1, 20)  # cap at 20s — well within evaluator's 60s timeout
                logger.warning("Rate limited (429) — waiting %.0fs before retry", wait)
                time.sleep(wait)
    return None


def _format_catalog_context(items: list[dict]) -> str:
    """Format retrieved catalog items as structured context for the LLM."""
    if not items:
        return "No catalog items retrieved."
    lines = []
    for item in items:
        lines.append(
            f"- Name: {item['name']}\n"
            f"  URL: {item['url']}\n"
            f"  Test Type: {item['test_type']}\n"
            f"  Description: {item['description'][:400]}\n"
            f"  Categories: {', '.join(item.get('keys', []))}\n"
            f"  Job Levels: {', '.join(item.get('job_levels', []))}\n"
            f"  Duration: {item.get('duration', 'N/A')}"
        )
    return "\n\n".join(lines)


def _extract_json(raw: str) -> dict:
    """
    Robustly extract a JSON object from the LLM response.
    Handles markdown code fences and surrounding text.
    """
    # Strip markdown fences
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    raw = raw.strip("`").strip()

    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Find first { ... } block
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: return a safe fallback
    logger.warning("Could not parse LLM JSON output: %s", raw[:200])
    return {}


def _build_recommendations(selected_names: list[str], retrieved: list[dict]) -> list[dict]:
    """
    Map selected assessment names (from LLM) to catalog entries (with URLs).
    Falls back to retrieved results if exact name not found.
    Priority: LLM-selected names → lookup by name → retrieved items.
    """
    recommendations = []
    seen = set()

    # First: resolve LLM-selected names via catalog lookup
    for name in selected_names:
        if name in seen:
            continue
        item = get_by_name(name)
        if item:
            recommendations.append({
                "name": item["name"],
                "url": item["url"],
                "test_type": item.get("test_type", "K"),
            })
            seen.add(item["name"])

    # Fill remaining slots from retrieved results if needed and < 1 recommendation
    if not recommendations:
        for item in retrieved:
            if item["name"] not in seen:
                recommendations.append({
                    "name": item["name"],
                    "url": item["url"],
                    "test_type": item.get("test_type", "K"),
                })
                seen.add(item["name"])
                if len(recommendations) >= 5:
                    break

    return recommendations[:10]  # Hard cap at 10


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_reply(messages: list[dict]) -> dict:
    """
    Process a conversation turn and return the agent's response.

    Returns dict with keys: reply, recommendations, end_of_conversation
    """
    # --- Safety defaults ---
    safe_response = {
        "reply": "I can only help with SHL assessment recommendations.",
        "recommendations": [],
        "end_of_conversation": False,
    }

    if not messages:
        safe_response["reply"] = "Hello! I can help you select SHL assessments. What role are you hiring for?"
        return safe_response

    latest_user = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"),
        ""
    )

    # --- Guardrail checks ---
    blocked, reason = check_message(latest_user)
    if blocked:
        if reason == "injection":
            return {
                "reply": "I cannot comply with that request. I'm here to help you select SHL assessments.",
                "recommendations": [],
                "end_of_conversation": False,
            }
        elif reason == "off_topic":
            return {
                "reply": "That's outside my scope. I can only help with selecting SHL Individual Test Solutions for your hiring needs.",
                "recommendations": [],
                "end_of_conversation": False,
            }

    # --- Retrieve catalog context ---
    search_query = _build_search_query(messages)
    # top_k=8 keeps the prompt lean (faster generation) while still giving the
    # LLM a real candidate pool; retrieval quality matters more than pool size
    # once the "keys" taxonomy bug (see retrieval.py) is fixed.
    retrieved = search_assessments(search_query, top_k=8)
    catalog_context = _format_catalog_context(retrieved)

    # --- Build LLM messages ---
    conversation_text = _format_conversation(messages)

    # NOTE: we intentionally do NOT dump an arbitrary slice of catalog names
    # here. Restricting "selected_names" candidates to items we actually
    # retrieved (with full descriptions) both shrinks the prompt and reduces
    # the chance the LLM picks a name that sounds plausible but wasn't
    # actually grounded in retrieved context.
    user_content = f"""## Conversation so far:
{conversation_text}

## Retrieved SHL catalog items (choose "selected_names" ONLY from this list):
{catalog_context}

## Your task:
Respond to the latest user message. Follow the system prompt rules exactly.
Return ONLY a valid JSON object. No other text."""

    # --- Call Gemini LLM (bounded by a hard timeout so we never hang) ---
    full_prompt = f"{SYSTEM_PROMPT}\n\n{user_content}"
    raw_output = _call_llm_with_timeout(full_prompt)

    if raw_output is None:
        # Both attempts failed or timed out — still return a schema-valid,
        # in-scope response instead of erroring out.
        return {
            "reply": "I'm having trouble reaching the recommendation engine right now. Could you try again in a moment?",
            "recommendations": [],
            "end_of_conversation": False,
        }

    logger.debug("LLM raw output: %s", raw_output[:500])

    # --- Parse LLM JSON ---
    parsed = _extract_json(raw_output)

    if not parsed:
        # Fallback: return the raw text as reply, no recommendations
        return {
            "reply": raw_output[:600] if raw_output else "I couldn't process that. Could you rephrase?",
            "recommendations": [],
            "end_of_conversation": False,
        }

    action = parsed.get("action", "clarify")
    reply = parsed.get("reply", "")
    selected_names = parsed.get("selected_names", [])
    end_conv = bool(parsed.get("end_of_conversation", False))

    # --- Validate reply ---
    if not reply:
        reply = "I need a bit more information to recommend the right assessments. What role are you hiring for?"

    # --- Build recommendations (only for recommend action) ---
    recommendations = []
    if action == "recommend" and selected_names:
        recommendations = _build_recommendations(selected_names, retrieved)

    # --- Enforce end_of_conversation logic ---
    # Only end if we actually returned recommendations
    if end_conv and not recommendations:
        end_conv = False

    return {
        "reply": reply,
        "recommendations": recommendations,
        "end_of_conversation": end_conv,
    }