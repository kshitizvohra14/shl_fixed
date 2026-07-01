from pydantic import BaseModel, field_validator
from typing import List


class Message(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        if v not in ("user", "assistant", "system"):
            raise ValueError("role must be 'user', 'assistant', or 'system'")
        return v


class ChatRequest(BaseModel):
    messages: List[Message]

    @field_validator("messages")
    @classmethod
    def messages_must_not_be_empty(cls, v: List[Message]) -> List[Message]:
        if not v:
            raise ValueError("messages list must not be empty")
        # Enforce max 8 turns (as per assignment spec)
        if len(v) > 8:
            v = v[-8:]
        return v


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation]
    end_of_conversation: bool
