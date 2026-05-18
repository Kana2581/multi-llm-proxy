"""Inbound OpenAI /v1/responses translation.

Translates a Responses-format request into the proxy's internal OpenAI Chat
Completions IR so the existing adapter pipeline can serve it, then translates
the IR response (or stream) back into Responses format for the client.

First version supports: text + image input, `function` tools (request and
response sides), `instructions`, basic generation params. Streaming and
stateful features (previous_response_id / conversation / store / background)
are intentionally unsupported — main.py rejects those before we get here.
"""
from __future__ import annotations
import json
import time
import uuid
from typing import Any, AsyncGenerator
from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    Tool,
    FunctionDef,
    ToolCall,
    ToolCallFunction,
    ResponsesRequest,
    ResponsesInputItem,
)


# Mapping from OpenAI Chat finish_reason to Responses (status, incomplete_reason).
# `tool_calls` is `completed` because the function_call items in output[] are
# themselves the signal that the model wants tools invoked.
_FINISH_TO_STATUS = {
    "stop": ("completed", None),
    "tool_calls": ("completed", None),
    "length": ("incomplete", "max_output_tokens"),
    "content_filter": ("incomplete", "content_filter"),
}


_BUILTIN_TOOL_TYPES = {
    "web_search", "web_search_preview", "file_search", "code_interpreter",
    "computer_use_preview", "computer_use", "image_generation", "mcp",
}


def _output_text_from_parts(parts: list[dict]) -> str:
    """Collapse a Responses content-part array into a plain string.

    Handles both input-side parts (`input_text`) and assistant echoes
    (`output_text`). Anything else (refusals, audio, etc.) is ignored.
    """
    out: list[str] = []
    for p in parts:
        if not isinstance(p, dict):
            continue
        ptype = p.get("type")
        if ptype in ("input_text", "output_text", "text"):
            out.append(p.get("text", ""))
    return "".join(out)


def _image_part_to_openai(part: dict) -> dict | None:
    """Convert a Responses `input_image` part to an OpenAI `image_url` part.

    Responses accepts either {image_url: "<url-or-data-uri>"} or
    {file_id: "..."}. We can only forward URL/data-URI; file_id refers to
    OpenAI's Files API and would require a separate fetch.
    """
    url = part.get("image_url")
    if isinstance(url, dict):
        # SDK sometimes nests as {image_url: {url: ..., detail: ...}}
        url = url.get("url")
    if isinstance(url, str) and url:
        detail = part.get("detail")
        out: dict = {"type": "image_url", "image_url": {"url": url}}
        if detail:
            out["image_url"]["detail"] = detail
        return out
    return None


def _coerce_tool_output(output: Any) -> str:
    """`function_call_output.output` can be a string or a list of parts."""
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return _output_text_from_parts(output)
    return json.dumps(output, ensure_ascii=False)


def _normalize_tool_choice(tc: Any) -> Any:
    """Responses tool_choice → OpenAI Chat tool_choice.

    Responses uses {type:"function", name:"X"}; Chat uses
    {type:"function", function:{name:"X"}}. String forms (auto/none/required)
    pass through.
    """
    if tc is None or isinstance(tc, str):
        return tc
    if isinstance(tc, dict):
        t = tc.get("type")
        if t == "function" and tc.get("name"):
            return {"type": "function", "function": {"name": tc["name"]}}
        if t in _BUILTIN_TOOL_TYPES:
            raise ValueError(f"built-in tool '{t}' is not supported by this proxy")
    return tc


def request_to_openai(req: ResponsesRequest) -> ChatCompletionRequest:
    messages: list[Message] = []

    if req.instructions:
        messages.append(Message(role="system", content=req.instructions))

    # Plain string input is shorthand for a single user message
    if isinstance(req.input, str):
        messages.append(Message(role="user", content=req.input))
        items: list[ResponsesInputItem] = []
    else:
        items = req.input

    for item in items:
        itype = item.type or "message"

        if itype == "message":
            role = item.role or "user"
            # Responses uses "developer" as a high-priority system role
            if role == "developer":
                role = "system"

            content = item.content
            if isinstance(content, str):
                messages.append(Message(role=role, content=content))
                continue
            if not isinstance(content, list):
                continue

            text_parts: list[str] = []
            image_parts: list[dict] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("input_text", "output_text", "text"):
                    text_parts.append(part.get("text", ""))
                elif ptype in ("input_image", "image"):
                    img = _image_part_to_openai(part)
                    if img:
                        image_parts.append(img)
                # refusal / audio / file parts are silently dropped

            text_combined = "".join(text_parts) if text_parts else None
            if image_parts:
                merged: list[dict] = []
                if text_combined:
                    merged.append({"type": "text", "text": text_combined})
                merged.extend(image_parts)
                messages.append(Message(role=role, content=merged))  # type: ignore[arg-type]
            elif text_combined is not None:
                messages.append(Message(role=role, content=text_combined))

        elif itype == "function_call":
            # call_id is reused as OpenAI's tool_call.id — same string format
            call_id = item.call_id or item.id or f"call_{uuid.uuid4().hex[:8]}"
            tc = ToolCall(
                id=call_id,
                type="function",
                function=ToolCallFunction(
                    name=item.name or "",
                    arguments=item.arguments or "",
                ),
            )
            # Attach to the previous assistant message if possible; otherwise
            # synthesize a new one. OpenAI Chat requires tool_calls to live on
            # an assistant turn, so we can't emit it as a standalone message.
            if messages and messages[-1].role == "assistant":
                prev = messages[-1]
                prev.tool_calls = (prev.tool_calls or []) + [tc]
            else:
                messages.append(Message(role="assistant", content=None, tool_calls=[tc]))

        elif itype == "function_call_output":
            messages.append(Message(
                role="tool",
                content=_coerce_tool_output(item.output),
                tool_call_id=item.call_id or "",
            ))

        # reasoning / web_search_call / etc. items appearing in input are
        # echoes of prior assistant turns and have no Chat-IR equivalent —
        # drop them silently.

    tools: list[Tool] = []
    if req.tools:
        for t in req.tools:
            if t.type in _BUILTIN_TOOL_TYPES:
                continue  # silently skip built-in tools the proxy can't serve
            tools.append(Tool(
                type="function",
                function=FunctionDef(
                    name=t.name,
                    description=t.description,
                    parameters=t.parameters,
                    strict=t.strict,
                ),
            ))

    return ChatCompletionRequest(
        model=req.model,
        messages=messages,
        max_tokens=req.max_output_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        stream=req.stream,
        stop=req.stop,
        tools=tools or None,
        tool_choice=_normalize_tool_choice(req.tool_choice),
        user=req.user,
    )


def _build_output_items(
    msg_content: str | None,
    tool_calls: list[ToolCall] | None,
) -> list[dict]:
    """Construct the Responses `output[]` array from an IR assistant message."""
    items: list[dict] = []
    if msg_content:
        items.append({
            "type": "message",
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": msg_content, "annotations": []}],
        })
    for tc in tool_calls or []:
        items.append({
            "type": "function_call",
            "id": f"fc_{uuid.uuid4().hex[:24]}",
            "status": "completed",
            "call_id": tc.id,
            "name": tc.function.name,
            "arguments": tc.function.arguments or "",
        })
    return items


def response_to_responses(resp: ChatCompletionResponse, model: str) -> dict:
    choice = resp.choices[0]
    msg = choice.message

    output = _build_output_items(msg.content, msg.tool_calls)

    status, incomplete_reason = _FINISH_TO_STATUS.get(
        choice.finish_reason or "stop", ("completed", None)
    )

    out: dict = {
        "id": f"resp_{uuid.uuid4().hex[:24]}",
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": model,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "metadata": {},
        "error": None,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
    }
    if resp.usage:
        out["usage"] = {
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }
    return out


def _sse(event_type: str, payload: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def stream_to_responses(
    openai_stream: AsyncGenerator[str, None],
    model: str,
) -> AsyncGenerator[str, None]:
    """Re-encode an OpenAI Chat SSE stream as Responses API SSE events.

    Lifts a flat `delta` stream into a nested event hierarchy:

        response.created → response.in_progress
        → output_item.added (message)
          → content_part.added (output_text)
            → output_text.delta * N
          → output_text.done / content_part.done
        → output_item.done
        → output_item.added (function_call)
          → function_call_arguments.delta * N
          → function_call_arguments.done
        → output_item.done
        → response.completed

    State machine maintains the open text block (at most one) and any number
    of in-flight function_call items keyed by the upstream tool_call index.
    """
    response_id = f"resp_{uuid.uuid4().hex[:24]}"
    created_at = int(time.time())
    seq = 0

    started = False

    text_item_id: str | None = None
    text_output_index: int | None = None
    text_content_index = 0
    text_buffer = ""
    text_part_open = False

    # tc_index → {item_id, call_id, output_index, name, args_buf}
    tool_state: dict[int, dict[str, Any]] = {}
    next_output_index = 0

    final_finish: str | None = None
    prompt_tokens = 0
    completion_tokens = 0

    def envelope(status: str, output: list[dict], incomplete_reason: str | None,
                 include_usage: bool) -> dict:
        env: dict = {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "status": status,
            "model": model,
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "metadata": {},
            "error": None,
            "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        }
        if include_usage:
            env["usage"] = {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        return env

    def emit(event_type: str, **fields: Any) -> str:
        nonlocal seq
        payload = {"type": event_type, "sequence_number": seq, **fields}
        seq += 1
        return _sse(event_type, payload)

    def text_message_item(status: str) -> dict:
        return {
            "type": "message",
            "id": text_item_id,
            "status": status,
            "role": "assistant",
            "content": [{"type": "output_text", "text": text_buffer, "annotations": []}]
                if status == "completed" else [],
        }

    def tool_item(slot: dict, status: str) -> dict:
        return {
            "type": "function_call",
            "id": slot["item_id"],
            "status": status,
            "call_id": slot["call_id"],
            "name": slot["name"],
            "arguments": slot["args_buf"] if status == "completed" else "",
        }

    def close_text_block() -> list[str]:
        """Emit output_text.done → content_part.done → output_item.done."""
        nonlocal text_part_open
        events = [
            emit("response.output_text.done",
                 item_id=text_item_id, output_index=text_output_index,
                 content_index=text_content_index, text=text_buffer),
            emit("response.content_part.done",
                 item_id=text_item_id, output_index=text_output_index,
                 content_index=text_content_index,
                 part={"type": "output_text", "text": text_buffer, "annotations": []}),
            emit("response.output_item.done",
                 output_index=text_output_index, item=text_message_item("completed")),
        ]
        text_part_open = False
        return events

    def close_tool_block(slot: dict) -> list[str]:
        return [
            emit("response.function_call_arguments.done",
                 item_id=slot["item_id"], output_index=slot["output_index"],
                 arguments=slot["args_buf"]),
            emit("response.output_item.done",
                 output_index=slot["output_index"], item=tool_item(slot, "completed")),
        ]

    async for line in openai_stream:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload_raw = line[5:].strip()
        if not payload_raw or payload_raw == "[DONE]":
            continue
        try:
            chunk = json.loads(payload_raw)
        except json.JSONDecodeError:
            continue

        if not started:
            started = True
            yield emit("response.created", response=envelope("in_progress", [], None, False))
            yield emit("response.in_progress", response=envelope("in_progress", [], None, False))

        choices = chunk.get("choices") or []
        if not choices:
            usage = chunk.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            completion_tokens = usage.get("completion_tokens", completion_tokens)
            continue

        choice = choices[0]
        delta = choice.get("delta") or {}
        finish = choice.get("finish_reason")

        text = delta.get("content")
        if text:
            if text_item_id is None:
                text_item_id = f"msg_{uuid.uuid4().hex[:24]}"
                text_output_index = next_output_index
                next_output_index += 1
                yield emit("response.output_item.added",
                           output_index=text_output_index,
                           item=text_message_item("in_progress"))
                yield emit("response.content_part.added",
                           item_id=text_item_id, output_index=text_output_index,
                           content_index=text_content_index,
                           part={"type": "output_text", "text": "", "annotations": []})
                text_part_open = True
            text_buffer += text
            yield emit("response.output_text.delta",
                       item_id=text_item_id, output_index=text_output_index,
                       content_index=text_content_index, delta=text)

        for tc in delta.get("tool_calls") or []:
            tc_idx = tc.get("index", 0)
            fn = tc.get("function") or {}

            if tc_idx not in tool_state:
                # A function_call item can't share the message item with text;
                # close any open text block before opening a tool item.
                if text_part_open:
                    for ev in close_text_block():
                        yield ev

                item_id = f"fc_{uuid.uuid4().hex[:24]}"
                call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
                output_index = next_output_index
                next_output_index += 1
                slot: dict[str, Any] = {
                    "item_id": item_id,
                    "call_id": call_id,
                    "output_index": output_index,
                    "name": fn.get("name", ""),
                    "args_buf": "",
                }
                tool_state[tc_idx] = slot
                yield emit("response.output_item.added",
                           output_index=output_index,
                           item={"type": "function_call", "id": item_id,
                                 "status": "in_progress", "call_id": call_id,
                                 "name": slot["name"], "arguments": ""})
            else:
                slot = tool_state[tc_idx]
                if fn.get("name") and not slot["name"]:
                    slot["name"] = fn["name"]

            args_chunk = fn.get("arguments")
            if args_chunk:
                slot["args_buf"] += args_chunk
                yield emit("response.function_call_arguments.delta",
                           item_id=slot["item_id"], output_index=slot["output_index"],
                           delta=args_chunk)

        if finish and final_finish is None:
            final_finish = finish

    # Upstream closed — flush any open items, then emit terminal lifecycle event.
    if not started:
        # No chunks ever arrived; emit a minimal completed response so the client
        # sees a well-formed event sequence rather than an empty body.
        yield emit("response.created", response=envelope("in_progress", [], None, False))
        yield emit("response.in_progress", response=envelope("in_progress", [], None, False))

    if text_part_open:
        for ev in close_text_block():
            yield ev

    for slot in tool_state.values():
        for ev in close_tool_block(slot):
            yield ev

    final_output: list[dict] = []
    if text_item_id is not None:
        final_output.append(text_message_item("completed"))
    for slot in tool_state.values():
        final_output.append(tool_item(slot, "completed"))

    status, incomplete_reason = _FINISH_TO_STATUS.get(
        final_finish or "stop", ("completed", None)
    )
    terminal_event = "response.completed" if status == "completed" else "response.incomplete"
    yield emit(terminal_event,
               response=envelope(status, final_output, incomplete_reason, True))
