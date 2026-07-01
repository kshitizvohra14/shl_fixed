import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app.schemas import ChatRequest, ChatResponse, Recommendation
from app.agent import generate_reply

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health")
def health():
    """Readiness check — returns 200 OK when service is up."""
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Stateless chat endpoint.
    Accepts full conversation history, returns next agent reply
    and optionally a structured shortlist of SHL assessments.
    """
    messages = [m.model_dump() for m in request.messages]

    try:
        result = generate_reply(messages)
    except Exception as e:
        logger.exception("Unexpected error in generate_reply")
        raise HTTPException(status_code=500, detail=str(e))

    # Ensure schema compliance
    raw_recs = result.get("recommendations", [])
    recommendations = []
    for rec in raw_recs:
        if isinstance(rec, dict) and rec.get("name") and rec.get("url") and rec.get("test_type"):
            recommendations.append(
                Recommendation(
                    name=rec["name"],
                    url=rec["url"],
                    test_type=rec["test_type"],
                )
            )

    return ChatResponse(
        reply=result.get("reply", ""),
        recommendations=recommendations,
        end_of_conversation=bool(result.get("end_of_conversation", False)),
    )
