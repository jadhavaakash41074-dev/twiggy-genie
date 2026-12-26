from typing import Any

from pydantic import BaseModel, Field


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = None
    via_voice: bool = False


class AgentToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result_summary: str


class AgentChatResponse(BaseModel):
    reply: str
    session_id: str
    tool_calls: list[AgentToolCall] = Field(default_factory=list)
