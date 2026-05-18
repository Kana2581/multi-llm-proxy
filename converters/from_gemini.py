"""Inbound Google Gemini :generateContent translation.

Translates a Gemini-format request into the proxy's internal OpenAI IR
so the existing adapter pipeline can serve it, then translates the
OpenAI-shaped response (or stream) back into Gemini format.
"""
from __future__ import annotations
import json
import time
import uuid
from typing import Any, AsyncGenerator
from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    GeminiRequest,
    Message,
    Tool,
    FunctionDef,
    ToolCall,
    ToolCallFunction,
)


_OPENAI_TO_GEMINI_FINISH = {
    "stop": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
    "tool_calls": "STOP",
}


def _lowercase_types(schema: Any) -> Any:
    """Inverse of converters/to_gemini._upcase_types — Gemini schemas use uppercase
    type tokens (STRING/OBJECT/...); OpenAI tool schemas use lowercase."""
    if isinstance(schema, dict):
        return {
            k: schema[k].lower() if k == "type" and isinstance(schema[k], str) else _lowercase_types(v)
            for k, v in schema.items()
        }
    if isinstance(schema, list):
        return [_lowercase_types(i) for i in schema]
    return schema


def _system_text(req: GeminiRequest) -> str:
    if not req.systemInstruction:
        return ""
    return "".join(p.text or "" for p in req.systemInstruction.parts if p.text)


def request_to_openai(req: GeminiRequest, model: str) -> ChatCompletionRequest:
    messages: list[Message] = []

    sys_text = _system_text(req)
    if sys_text:
        messages.append(Message(role="system", content=sys_text))

    # Pair Gemini functionCalls with their later functionResponses to recover
    # OpenAI tool_call_ids. Two strategies, in priority order:
    #   1. If Gemini provided an explicit `id` on both sides (newer API), use it.
    #   2. Otherwise fall back to a FIFO queue per function name — this handles
    #      parallel calls to the same tool in one turn (e.g. get_weather twice),
    #      which a single name->id map would clobber.
    pending_ids_by_name: dict[str, list[str]] = {}
    explicit_id_map: dict[str, str] = {}

    for content in req.contents:
        role_in = content.role or "user"
        oai_role = "assistant" if role_in == "model" else "user"

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        tool_responses: list[tuple[str, str]] = []  # (call_id, text)
        image_parts: list[dict] = []

        for part in content.parts:
            if part.text is not None:
                text_parts.append(part.text)
            elif part.functionCall:
                fc = part.functionCall
                fn_name = fc.get("name", "")
                gemini_id = fc.get("id")
                call_id = f"call_{uuid.uuid4().hex[:8]}"
                if gemini_id:
                    explicit_id_map[gemini_id] = call_id
                pending_ids_by_name.setdefault(fn_name, []).append(call_id)
                tool_calls.append(ToolCall(
                    id=call_id,
                    type="function",
                    function=ToolCallFunction(
                        name=fn_name,
                        arguments=json.dumps(fc.get("args", {})),
                    ),
                ))
            elif part.functionResponse:
                fr = part.functionResponse
                fn_name = fr.get("name", "")
                resp_obj = fr.get("response", {})
                resp_text = json.dumps(resp_obj) if not isinstance(resp_obj, str) else resp_obj

                gemini_id = fr.get("id")
                call_id: str | None = None
                if gemini_id and gemini_id in explicit_id_map:
                    call_id = explicit_id_map[gemini_id]
                else:
                    queue = pending_ids_by_name.get(fn_name)
                    if queue:
                        call_id = queue.pop(0)
                if call_id is None:
                    call_id = f"call_{uuid.uuid4().hex[:8]}"
                tool_responses.append((call_id, resp_text))
            elif part.inlineData:
                inline = part.inlineData
                media = inline.get("mimeType") or inline.get("mime_type") or "image/jpeg"
                data = inline.get("data", "")
                # The Google genai SDK encodes inline bytes with URL-safe base64
                # ('-' and '_'); data: URIs and OpenAI vision endpoints expect
                # standard base64 ('+' and '/'). Normalize so downstream decode works.
                if "-" in data or "_" in data:
                    data = data.replace("-", "+").replace("_", "/")
                image_parts.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})

        # Tool responses become standalone "tool" messages
        for call_id, resp_text in tool_responses:
            messages.append(Message(role="tool", content=resp_text, tool_call_id=call_id))

        if not (text_parts or tool_calls or image_parts):
            continue

        text_combined = "".join(text_parts) if text_parts else None

        if oai_role == "assistant":
            messages.append(Message(
                role="assistant",
                content=text_combined,
                tool_calls=tool_calls or None,
            ))
        else:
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
        for tool in req.tools:
            for decl in tool.function_declarations or []:
                tools.append(Tool(
                    type="function",
                    function=FunctionDef(
                        name=decl.name,
                        description=decl.description,
                        parameters=_lowercase_types(decl.parameters) if decl.parameters else None,
                    ),
                ))

    gen = req.generationConfig
    return ChatCompletionRequest(
        model=model,
        messages=messages,
        max_tokens=gen.maxOutputTokens if gen else None,
        temperature=gen.temperature if gen else None,
        top_p=gen.topP if gen else None,
        stream=False,
        stop=gen.stopSequences if gen else None,
        tools=tools or None,
    )


def response_to_gemini(resp: ChatCompletionResponse) -> dict:
    choice = resp.choices[0]
    msg = choice.message

    parts: list[dict] = []
    if msg.content:
        parts.append({"text": msg.content})
    if msg.tool_calls:
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError:
                args = {}
            parts.append({"functionCall": {"name": tc.function.name, "args": args}})

    if not parts:
        parts = [{"text": ""}]

    finish = _OPENAI_TO_GEMINI_FINISH.get(choice.finish_reason, "STOP")

    out: dict = {
        "candidates": [{
            "content": {"role": "model", "parts": parts},
            "finishReason": finish,
            "index": 0,
        }],
    }
    if resp.usage:
        out["usageMetadata"] = {
            "promptTokenCount": resp.usage.prompt_tokens,
            "candidatesTokenCount": resp.usage.completion_tokens,
            "totalTokenCount": resp.usage.total_tokens,
        }
    return out


def _gemini_chunk(parts: list[dict], finish_reason: str | None = None, usage: dict | None = None) -> str:
    candidate: dict = {
        "content": {"role": "model", "parts": parts},
        "index": 0,
    }
    if finish_reason:
        candidate["finishReason"] = finish_reason
    payload: dict = {"candidates": [candidate]}
    if usage:
        payload["usageMetadata"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def stream_to_gemini(
    openai_stream: AsyncGenerator[str, None],
) -> AsyncGenerator[str, None]:
    """Re-encode an OpenAI-format SSE stream as Gemini :streamGenerateContent SSE."""
    tool_acc: dict[int, dict[str, str]] = {}  # idx -> {"name", "args"}
    final_finish: str | None = None
    prompt_tokens = 0
    completion_tokens = 0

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
            yield _gemini_chunk([{"text": text}])

        for tc in delta.get("tool_calls") or []:
            idx = tc.get("index", 0)
            slot = tool_acc.setdefault(idx, {"name": "", "args": ""})
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            if fn.get("arguments"):
                slot["args"] += fn["arguments"]

        if finish and final_finish is None:
            final_finish = finish

    # Emit completed tool calls (Gemini delivers functionCall atomically)
    for slot in tool_acc.values():
        try:
            args = json.loads(slot["args"]) if slot["args"] else {}
        except json.JSONDecodeError:
            args = {}
        yield _gemini_chunk([{"functionCall": {"name": slot["name"], "args": args}}])

    finish_token = _OPENAI_TO_GEMINI_FINISH.get(final_finish or "stop", "STOP")
    usage = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": completion_tokens,
        "totalTokenCount": prompt_tokens + completion_tokens,
    }
    yield _gemini_chunk([{"text": ""}], finish_reason=finish_token, usage=usage)
