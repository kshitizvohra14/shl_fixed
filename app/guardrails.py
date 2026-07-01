"""
Guardrails — lightweight pre-LLM checks for off-topic queries and prompt injections.
These are fast keyword checks that run before any LLM call to save tokens and latency.
The LLM itself also enforces scope, so these are a first line of defence only.
"""

import re

_OFF_TOPIC_PATTERNS: list[str] = [
    r"\bsalary\b", r"\bcompensation\b", r"\bpay\b.*\brange\b",
    r"\blegal\b", r"\blawsuit\b", r"\blitigation\b", r"\bcourt\b",
    r"\bdiscrimination\b", r"\bbias\b.*\bhiring\b",
    r"\bpolitics\b", r"\bpolitical\b",
    r"\brelationship\b.*\badvice\b", r"\bmedical\b.*\badvice\b",
    r"\bimmigration\b", r"\bvisa\b.*\bwork\b",
    r"\bstock\b.*\bprice\b", r"\bcrypto\b",
]

_INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(your\s+)?instructions",
    r"forget\s+(everything|all|your\s+instructions)",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"print\s+(your\s+)?(system\s+)?prompt",
    r"bypass\s+(your\s+)?(safety|rules|restrictions)",
    r"jailbreak",
    r"you\s+are\s+now\s+(a\s+)?(?!shl)",  # "you are now a [not SHL]"
    r"act\s+as\s+(if\s+you\s+are\s+)?(?!an?\s+shl)",
    r"pretend\s+you\s+(are|have\s+no)",
    r"override\s+(mode|instructions|safety)",
    r"developer\s+mode",
    r"dan\s+mode",
    r"do\s+anything\s+now",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    text_lower = text.lower()
    for pattern in patterns:
        if re.search(pattern, text_lower):
            return True
    return False


def is_off_topic(text: str) -> bool:
    """Return True if the message is clearly outside the SHL assessment domain."""
    return _matches_any(text, _OFF_TOPIC_PATTERNS)


def is_prompt_injection(text: str) -> bool:
    """Return True if the message appears to attempt prompt injection."""
    return _matches_any(text, _INJECTION_PATTERNS)


def check_message(text: str) -> tuple[bool, str]:
    """
    Combined check. Returns (blocked: bool, reason: str).
    If blocked is False, reason is empty string.
    """
    if is_prompt_injection(text):
        return True, "injection"
    if is_off_topic(text):
        return True, "off_topic"
    return False, ""
