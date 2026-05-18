"""OpenAI <-> Google Gemini format converters."""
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


def _upcase_types(schema: Any) -> Any:
    """Recursively convert JSON Schema type strings to uppercase for Gemini."""
    if isinstance(schema, dict):
        return {
            k: schema[k].upper() if k == "type" and isinstance(schema[k], str) else _upcase_types(v)
            for k, v in schema.items()
        }
    if isinstance(schema, list):
        return [_upcase_types(i) for i in schema]
    return schema


def _get_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else (p.text or "") for p in content)
    return ""


def build_request(request: ChatCompletionRequest, model: str) -> dict:
    # Build a lookup table: tool_call_id -> function_name (needed for tool results)
    tool_id_to_name: dict[str, str] = {}
    for msg in request.messages:
        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_id_to_name[tc.id] = tc.function.name

    contents: list[dict] = []
    system_parts: list[str] = []

    for msg in request.messages:
        role = msg.role

        if role == "system":
            system_parts.append(_get_text(msg.content))

        elif role == "user":
            if isinstance(msg.content, list):
                parts = []
                for block in msg.content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            parts.append({"text": block["text"]})
                    else:
                        if block.type == "text":
                            parts.append({"text": block.text or ""})
                contents.append({"role": "user", "parts": parts})
            else:
                contents.append({"role": "user", "parts": [{"text": _get_text(msg.content)}]})

        elif role == "assistant":
            parts = []
            if msg.content:
                parts.append({"text": _get_text(msg.content)})
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    parts.append({
                        "functionCall": {
                            "name": tc.function.name,
                            "args": json.loads(tc.function.arguments),
                        }
                    })
            contents.append({"role": "model", "parts": parts})

        elif role == "tool":
            fn_name = tool_id_to_name.get(msg.tool_call_id or "", "unknown_function")
            try:
                result_content = json.loads(_get_text(msg.content))
            except (json.JSONDecodeError, TypeError):
                result_content = {"result": _get_text(msg.content)}

            part = {
                "functionResponse": {
                    "name": fn_name,
                    "response": result_content,
                }
            }
            if contents and contents[-1]["role"] == "user":
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})

    payload: dict = {"contents": contents}

    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

    gen_config: dict = {}
    if request.temperature is not None:
        gen_config["temperature"] = request.temperature
    if request.top_p is not None:
        gen_config["topP"] = request.top_p
    if request.max_tokens:
        gen_config["maxOutputTokens"] = request.max_tokens
    if request.stop:
        gen_config["stopSequences"] = request.stop if isinstance(request.stop, list) else [request.stop]
    if gen_config:
        payload["generationConfig"] = gen_config

    if request.tools:
        payload["tools"] = [{
            "function_declarations": [
                {
                    "name": t.function.name,
                    "description": t.function.description or "",
                    **({"parameters": _upcase_types(t.function.parameters)} if t.function.parameters else {}),
                }
                for t in request.tools
            ]
        }]

    return payload


def parse_response(data: dict, request_model: str) -> ChatCompletionResponse:
    candidates = data.get("candidates", [])

    if not candidates:
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            object="chat.completion",
            created=int(time.time()),
            model=request_model,
            choices=[Choice(index=0, message=ResponseMessage(role="assistant", content=""), finish_reason="stop")],
        )

    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts", [])
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    for part in parts:
        if "text" in part:
            text_parts.append(part["text"])
        elif "functionCall" in part:
            fc = part["functionCall"]
            tool_calls.append(ToolCall(
                id=f"call_{uuid.uuid4().hex[:8]}",
                type="function",
                function=ToolCallFunction(
                    name=fc["name"],
                    arguments=json.dumps(fc.get("args", {})),
                ),
            ))

    text = "".join(text_parts) or None
    raw_finish = candidate.get("finishReason", "STOP")
    finish_map = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter", "RECITATION": "stop"}
    finish_reason = "tool_calls" if tool_calls else finish_map.get(raw_finish, "stop")

    usage_meta = data.get("usageMetadata", {})
    prompt_tokens = usage_meta.get("promptTokenCount", 0)
    completion_tokens = usage_meta.get("candidatesTokenCount", 0)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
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
