"""Inbound Anthropic Claude /v1/messages translation.

Translates a Claude-format request into the proxy's internal OpenAI IR
(ChatCompletionRequest) so the existing adapter pipeline can serve it,
then translates the OpenAI-shaped response (or stream) back into Claude
format for the client.
"""
from __future__ import annotations
import json
import time
import uuid
from typing import Any, AsyncGenerator
from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ClaudeRequest,
    Message,
    Tool,
    FunctionDef,
    ToolCall,
    ToolCallFunction,
)


_CLAUDE_TO_OPENAI_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}

_OPENAI_TO_CLAUDE_FINISH = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "end_turn",
}


def _system_to_text(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    parts: list[str] = []
    for block in system:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n\n".join(parts)


def _claude_image_to_openai(source: dict) -> dict:
    if source.get("type") == "base64":
        media = source.get("media_type", "image/jpeg")
        data = source.get("data", "")
        return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}
    if source.get("type") == "url":
        return {"type": "image_url", "image_url": {"url": source.get("url", "")}}
    return {"type": "image_url", "image_url": {"url": ""}}


def request_to_openai(req: ClaudeRequest) -> ChatCompletionRequest:
    messages: list[Message] = []

    system_text = _system_to_text(req.system)
    if system_text:
        messages.append(Message(role="system", content=system_text))

    for msg in req.messages:
        role = msg.role
        content = msg.content

        if isinstance(content, str):
            messages.append(Message(role=role, content=content))
            continue

        text_parts: list[str] = []
        image_parts: list[dict] = []
        tool_calls: list[ToolCall] = []
        tool_results: list[tuple[str, str]] = []

        for block in content:
            btype = block.type
            if btype == "text":
                text_parts.append(block.text or "")
            elif btype == "image" and block.source:
                image_parts.append(_claude_image_to_openai(block.source))
            elif btype == "tool_use" and role == "assistant":
                tool_calls.append(ToolCall(
                    id=block.id or f"call_{uuid.uuid4().hex[:8]}",
                    type="function",
                    function=ToolCallFunction(
                        name=block.name or "",
                        arguments=json.dumps(block.input or {}),
                    ),
                ))
            elif btype == "tool_result" and role == "user":
                if isinstance(block.content, str):
                    tr_text = block.content
                elif isinstance(block.content, list):
                    tr_text = " ".join(
                        b.get("text", "") for b in block.content if isinstance(b, dict) and b.get("type") == "text"
                    )
                else:
                    tr_text = ""
                tool_results.append((block.tool_use_id or "", tr_text))

        # Emit tool results first as separate `tool` role messages (OpenAI convention)
        for tool_use_id, tr_text in tool_results:
            messages.append(Message(role="tool", content=tr_text, tool_call_id=tool_use_id))

        text_combined = "".join(text_parts) if text_parts else None

        if role == "assistant":
            messages.append(Message(
                role="assistant",
                content=text_combined,
                tool_calls=tool_calls or None,
            ))
        elif role == "user":
            if image_parts:
                merged: list[dict] = []
                if text_combined:
                    merged.append({"type": "text", "text": text_combined})
                merged.extend(image_parts)
                messages.append(Message(role="user", content=merged))  # type: ignore[arg-type]
            elif text_combined is not None:
                messages.append(Message(role="user", content=text_combined))

    tools: list[Tool] = []
    if req.tools:
        for t in req.tools:
            tools.append(Tool(
                type="function",
                function=FunctionDef(
                    name=t.name,
                    description=t.description,
                    parameters=t.input_schema,
                ),
            ))

    tool_choice: Any = None
    if req.tool_choice:
        ct = req.tool_choice.get("type")
        if ct == "auto":
            tool_choice = "auto"
        elif ct == "any":
            tool_choice = "required"
        elif ct == "tool" and req.tool_choice.get("name"):
            tool_choice = {"type": "function", "function": {"name": req.tool_choice["name"]}}

    return ChatCompletionRequest(
        model=req.model,
        messages=messages,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        stream=req.stream,
        stop=req.stop_sequences,
        tools=tools or None,
        tool_choice=tool_choice,
    )


def response_to_claude(resp: ChatCompletionResponse, model: str) -> dict:
    choice = resp.choices[0]
    msg = choice.message

    content_blocks: list[dict] = []
    if msg.content:
        content_blocks.append({"type": "text", "text": msg.content})
    if msg.tool_calls:
        for tc in msg.tool_calls:
            try:
                tool_input = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError:
                tool_input = {"_raw": tc.function.arguments}
            content_blocks.append({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.function.name,
                "input": tool_input,
            })

    stop_reason = _OPENAI_TO_CLAUDE_FINISH.get(choice.finish_reason, "end_turn")

    out: dict = {
        "id": resp.id if resp.id.startswith("msg_") else f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
    }
    if resp.usage:
        out["usage"] = {
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
        }
    return out


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_to_claude(
    openai_stream: AsyncGenerator[str, None],
    model: str,
) -> AsyncGenerator[str, None]:
    """Re-encode an OpenAI-format SSE stream as Claude /v1/messages SSE events."""
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"

    started = False
    text_block_open = False
    tool_blocks: dict[int, int] = {}  # openai_tool_index -> claude_block_index
    next_block_index = 0
    final_finish: str | None = None
    output_tokens = 0
    input_tokens = 0

    async for line in openai_stream:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue

        if not started:
            yield _sse("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            })
            started = True

        choices = chunk.get("choices") or []
        if not choices:
            usage = chunk.get("usage") or {}
            input_tokens = usage.get("prompt_tokens", input_tokens)
            output_tokens = usage.get("completion_tokens", output_tokens)
            continue

        choice = choices[0]
        delta = choice.get("delta") or {}
        finish = choice.get("finish_reason")

        text = delta.get("content")
        if text:
            if not text_block_open:
                yield _sse("content_block_start", {
                    "type": "content_block_start",
                    "index": next_block_index,
                    "content_block": {"type": "text", "text": ""},
                })
                text_block_idx = next_block_index
                next_block_index += 1
                text_block_open = True
            yield _sse("content_block_delta", {
                "type": "content_block_delta",
                "index": text_block_idx,  # type: ignore[name-defined]
                "delta": {"type": "text_delta", "text": text},
            })

        for tc in delta.get("tool_calls") or []:
            tc_idx = tc.get("index", 0)
            fn = tc.get("function") or {}

            if tc_idx not in tool_blocks:
                if text_block_open:
                    yield _sse("content_block_stop", {
                        "type": "content_block_stop",
                        "index": text_block_idx,  # type: ignore[name-defined]
                    })
                    text_block_open = False
                claude_idx = next_block_index
                next_block_index += 1
                tool_blocks[tc_idx] = claude_idx
                yield _sse("content_block_start", {
                    "type": "content_block_start",
                    "index": claude_idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                        "name": fn.get("name", ""),
                        "input": {},
                    },
                })

            args = fn.get("arguments")
            if args:
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": tool_blocks[tc_idx],
                    "delta": {"type": "input_json_delta", "partial_json": args},
                })

        if finish and final_finish is None:
            final_finish = finish

    # Close any open blocks
    if text_block_open:
        yield _sse("content_block_stop", {
            "type": "content_block_stop",
            "index": text_block_idx,  # type: ignore[name-defined]
        })
    for claude_idx in tool_blocks.values():
        yield _sse("content_block_stop", {
            "type": "content_block_stop",
            "index": claude_idx,
        })

    stop_reason = _OPENAI_TO_CLAUDE_FINISH.get(final_finish or "stop", "end_turn")
    yield _sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    })
    yield _sse("message_stop", {"type": "message_stop"})
