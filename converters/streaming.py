import json
import time
import uuid
from typing import Optional


def make_chunk(
    content: Optional[str],
    finish_reason: Optional[str] = None,
    model: str = "unknown",
    chunk_id: Optional[str] = None,
    tool_call_index: Optional[int] = None,
    tool_call_id: Optional[str] = None,
    tool_call_name: Optional[str] = None,
    tool_call_args: Optional[str] = None,
) -> str:
    delta: dict = {}

    if content is not None:
        delta["content"] = content

    if tool_call_index is not None:
        tc: dict = {"index": tool_call_index, "type": "function", "function": {}}
        if tool_call_id:
            tc["id"] = tool_call_id
        if tool_call_name:
            tc["function"]["name"] = tool_call_name
        if tool_call_args is not None:
            tc["function"]["arguments"] = tool_call_args
        delta["tool_calls"] = [tc]

    chunk = {
        "id": chunk_id or f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def make_done() -> str:
    return "data: [DONE]\n\n"
