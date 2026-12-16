import json
from typing import Any, Literal, Optional, List
from pydantic import BaseModel, field_validator

Role = Literal["system", "user", "assistant", "tool"]

class ToolCall(BaseModel):
    """模型发起的一次工具调用"""

    id: str
    name: str
    arguments: dict[str, Any]

    @field_validator("arguments", mode="before")
    @classmethod
    def _parse_arguments(cls, v: Any) -> Any:
        if isinstance(v, str):
            return json.loads(v) if v.strip() else {}
        return v


class Message(BaseModel):
    role: Role
    content: Optional[str] = None
    tool_calls: List[ToolCall] = None
    tool_call_id: Optional[str] = None


def to_openai(self) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": self.role}
    if self.content:
        payload["content"] = self.content
    if self.tool_calls:
        payload["tool_calls"] = self.tool_calls
    if self.tool_call_id:
        payload["tool_call_id"] = self.tool_call_id
    return payload