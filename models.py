from __future__ import annotations
from typing import Any, Optional, Union
from pydantic import BaseModel, Field


class ContentPart(BaseModel):
    type: str
    text: Optional[str] = None
    image_url: Optional[dict] = None


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: ToolCallFunction


class Message(BaseModel):
    role: str
    content: Optional[Union[str, list[ContentPart]]] = None
    name: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None
    tool_call_id: Optional[str] = None


class FunctionDef(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[dict[str, Any]] = None
    strict: Optional[bool] = None


class Tool(BaseModel):
    type: str = "function"
    function: FunctionDef


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stream: bool = False
    tools: Optional[list[Tool]] = None
    tool_choice: Optional[Union[str, dict]] = None
    stop: Optional[Union[str, list[str]]] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    n: Optional[int] = None
    user: Optional[str] = None


class ResponseMessage(BaseModel):
    role: str = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Optional[Usage] = None


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]


# ── Anthropic Claude /v1/messages inbound format ──────────────────────────


class ClaudeContentBlock(BaseModel):
    type: str
    text: Optional[str] = None
    source: Optional[dict] = None
    id: Optional[str] = None
    name: Optional[str] = None
    input: Optional[dict] = None
    tool_use_id: Optional[str] = None
    content: Optional[Union[str, list[dict]]] = None


class ClaudeMessage(BaseModel):
    role: str
    content: Union[str, list[ClaudeContentBlock]]


class ClaudeTool(BaseModel):
    name: str
    description: Optional[str] = None
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ClaudeRequest(BaseModel):
    model: str
    messages: list[ClaudeMessage]
    max_tokens: int = 4096
    system: Optional[Union[str, list[dict]]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[list[str]] = None
    stream: bool = False
    tools: Optional[list[ClaudeTool]] = None
    tool_choice: Optional[dict] = None
    metadata: Optional[dict] = None


# ── Google Gemini :generateContent inbound format ─────────────────────────


class GeminiPart(BaseModel):
    text: Optional[str] = None
    functionCall: Optional[dict] = None
    functionResponse: Optional[dict] = None
    inlineData: Optional[dict] = None
    fileData: Optional[dict] = None


class GeminiContent(BaseModel):
    role: Optional[str] = None
    parts: list[GeminiPart]


class GeminiFunctionDecl(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[dict] = None


class GeminiTool(BaseModel):
    function_declarations: Optional[list[GeminiFunctionDecl]] = Field(
        default=None, alias="functionDeclarations"
    )

    model_config = {"populate_by_name": True}


class GeminiGenerationConfig(BaseModel):
    temperature: Optional[float] = None
    topP: Optional[float] = None
    topK: Optional[int] = None
    maxOutputTokens: Optional[int] = None
    stopSequences: Optional[list[str]] = None
    candidateCount: Optional[int] = None


class GeminiRequest(BaseModel):
    contents: list[GeminiContent]
    systemInstruction: Optional[GeminiContent] = None
    generationConfig: Optional[GeminiGenerationConfig] = None
    tools: Optional[list[GeminiTool]] = None
    toolConfig: Optional[dict] = None


# ── OpenAI /v1/responses inbound format ───────────────────────────────────


class ResponsesInputItem(BaseModel):
    """Union-shaped item in a Responses API `input` array.

    Discriminated on `type`. Carries every field used across:
      - `message`: role + content (str or list of {type:"input_text"|"input_image"|"output_text"|...})
      - `function_call`: call_id + name + arguments(JSON string)
      - `function_call_output`: call_id + output (str or list)
    Pydantic validation stays loose; the converter inspects `type`.
    """
    type: Optional[str] = None
    role: Optional[str] = None
    content: Optional[Union[str, list[dict]]] = None
    call_id: Optional[str] = None
    name: Optional[str] = None
    arguments: Optional[str] = None
    output: Optional[Union[str, list[dict]]] = None
    id: Optional[str] = None
    status: Optional[str] = None


class ResponsesFunctionTool(BaseModel):
    type: str = "function"
    name: Optional[str] = None
    description: Optional[str] = None
    parameters: Optional[dict[str, Any]] = None
    strict: Optional[bool] = None


class ResponsesRequest(BaseModel):
    model: str
    input: Union[str, list[ResponsesInputItem]]
    instructions: Optional[str] = None
    tools: Optional[list[ResponsesFunctionTool]] = None
    tool_choice: Optional[Union[str, dict]] = None
    parallel_tool_calls: Optional[bool] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    stop: Optional[Union[str, list[str]]] = None
    stream: bool = False
    metadata: Optional[dict] = None
    user: Optional[str] = None
    # Stateful / unsupported features — main.py rejects with 400 if set:
    previous_response_id: Optional[str] = None
    conversation: Optional[Any] = None
    store: Optional[bool] = None
    background: Optional[bool] = None
    include: Optional[list[str]] = None
    reasoning: Optional[dict] = None
