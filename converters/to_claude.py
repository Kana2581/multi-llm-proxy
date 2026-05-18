"""OpenAI <-> Anthropic Claude format converters."""
from __future__ import annotations
import json
import time
import uuid
from typing import Any
from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ResponseMessage,
    Usage,
    ToolCall,
    ToolCallFunction,
)

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"


def _get_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else (p.text or "") for p in content)
    return ""


def build_request(request: ChatCompletionRequest, model: str) -> dict:
    messages: list[dict] = []
    system_parts: list[str] = []

    for msg in request.messages:
        role = msg.role

        if role == "system":
            system_parts.append(_get_text(msg.content))

        elif role == "tool":
            tool_result = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": _get_text(msg.content),
            }
            if messages and messages[-1]["role"] == "user":
                c = messages[-1]["content"]
                if isinstance(c, list):
                    c.append(tool_result)
                else:
                    messages[-1]["content"] = [{"type": "text", "text": c}, tool_result]
            else:
                messages.append({"role": "user", "content": [tool_result]})

        elif role == "assistant":
            parts: list[dict] = []
            if msg.content:
                parts.append({"type": "text", "text": _get_text(msg.content)})
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    parts.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.function.name,
                        "input": json.loads(tc.function.arguments),
                    })
            messages.append({"role": "assistant", "content": parts or _get_text(msg.content)})

        else:  # user
            if isinstance(msg.content, list):
                parts = []
                for block in msg.content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            parts.append({"type": "text", "text": block["text"]})
                    else:
                        if block.type == "text":
                            parts.append({"type": "text", "text": block.text or ""})
                messages.append({"role": "user", "content": parts})
            else:
                messages.append({"role": "user", "content": _get_text(msg.content)})

    payload: dict = {
        "model": model,
        "max_tokens": request.max_tokens or 4096,
        "messages": messages,
    }

    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.top_p is not None:
        payload["top_p"] = request.top_p
    if request.stop:
        stops = request.stop if isinstance(request.stop, list) else [request.stop]
        payload["stop_sequences"] = stops

    if request.tools:
        payload["tools"] = [
            {
                "name": t.function.name,
                "description": t.function.description or "",
                "input_schema": t.function.parameters or {"type": "object", "properties": {}},
            }
            for t in request.tools
        ]

    return payload


def parse_response(data: dict, request_model: str) -> ChatCompletionResponse:
    content_blocks = data.get("content", [])
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    for block in content_blocks:
        if block.get("type") == "text":
            text_parts.append(block["text"])
        elif block.get("type") == "tool_use":
            tool_calls.append(ToolCall(
                id=block["id"],
                type="function",
                function=ToolCallFunction(
                    name=block["name"],
                    arguments=json.dumps(block["input"]),
                ),
            ))

    text = "".join(text_parts) or None
    stop_reason = data.get("stop_reason", "end_turn")
    finish_reason = "tool_calls" if tool_calls else ("stop" if stop_reason == "end_turn" else stop_reason)

    usage = data.get("usage", {})
    prompt_tokens = usage.get("input_tokens", 0)
    completion_tokens = usage.get("output_tokens", 0)

    return ChatCompletionResponse(
        id=data.get("id", f"chatcmpl-{uuid.uuid4().hex[:8]}"),
        object="chat.completion",
        created=int(time.time()),
        model=request_model,
        choices=[Choice(
            index=0,
            message=ResponseMessage(
                role="assistant",
                content=text,
                tool_calls=tool_calls or None,
            ),
            finish_reason=finish_reason,
        )],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
