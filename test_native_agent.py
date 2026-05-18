"""
原生 SDK Agent 测试 —— 多目标对比
不依赖 LangChain，手动实现工具调用循环

协议:
  1. OpenAI    POST /v1/chat/completions  (openai SDK)
  2. Anthropic POST /v1/messages          (anthropic SDK)
  3. Gemini    POST /v1beta/models/{m}:generateContent  (google-genai SDK)
  4. Responses POST /v1/responses         (openai SDK)

每轮循环: user → get_weather(北京) → get_weather(上海) → add → 最终答案(40)
"""

import json
import os
import time
from openai import OpenAI
import anthropic
from google import genai
from google.genai import types as gtypes

PASS = "✓"
FAIL = "✗"

TARGETS = [
    {
        "label": "ai-proxy",
        "base":  os.environ.get("PROXY_BASE_URL", "http://localhost:9099"),
        "key":   os.environ.get("PROXY_API_KEY", "sk-any"),
        "model": os.environ.get("PROXY_MODEL", "gpt-4o"),
    },
]

CITY_TEMPS = {"北京": 18, "Beijing": 18, "上海": 22, "Shanghai": 22}
EXPECTED_SUM = 40
MAX_TURNS = 10

PROMPT = (
    "请先调用 get_weather 工具分别查询北京和上海今天的气温，"
    "然后调用 add 工具把两个气温数值加在一起，最后告诉我总和是多少摄氏度。"
)

# ── 工具定义 ─────────────────────────────────────────────────────────────────

TOOLS_OPENAI = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "获取指定城市的当前气温",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string", "description": "城市名称"}},
                       "required": ["city"]},
    }},
    {"type": "function", "function": {
        "name": "add",
        "description": "计算两个整数的和",
        "parameters": {"type": "object",
                       "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                       "required": ["a", "b"]},
    }},
]

TOOLS_ANTHROPIC = [
    {"name": "get_weather", "description": "获取指定城市的当前气温",
     "input_schema": {"type": "object",
                      "properties": {"city": {"type": "string", "description": "城市名称"}},
                      "required": ["city"]}},
    {"name": "add", "description": "计算两个整数的和",
     "input_schema": {"type": "object",
                      "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                      "required": ["a", "b"]}},
]


TOOLS_RESPONSES = [
    {"type": "function", "name": "get_weather", "description": "获取指定城市的当前气温",
     "parameters": {"type": "object",
                    "properties": {"city": {"type": "string", "description": "城市名称"}},
                    "required": ["city"]}},
    {"type": "function", "name": "add", "description": "计算两个整数的和",
     "parameters": {"type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"]}},
]

# ── 工具执行 ─────────────────────────────────────────────────────────────────

def _exec(name: str, args: dict) -> str:
    if name == "get_weather":
        city = args["city"]
        temp = CITY_TEMPS.get(city)
        return f"{city}今天气温 {temp} 摄氏度" if temp else f"{city}: 数据不可用"
    if name == "add":
        return str(int(args["a"]) + int(args["b"]))
    return f"未知工具: {name}"


def _args(raw) -> dict:
    return raw if isinstance(raw, dict) else json.loads(raw)


# ── 各协议循环 ────────────────────────────────────────────────────────────────

def run_openai(base: str, key: str, model: str) -> tuple[str, int]:
    client = OpenAI(api_key=key, base_url=f"{base}/v1")
    messages = [{"role": "user", "content": PROMPT}]
    calls = 0

    for _ in range(MAX_TURNS):
        resp = client.chat.completions.create(
            model=model, messages=messages,
            tools=TOOLS_OPENAI, tool_choice="auto", max_tokens=512,
        )
        choice = resp.choices[0]
        messages.append(choice.message)

        if choice.finish_reason == "tool_calls":
            for tc in choice.message.tool_calls:
                calls += 1
                result = _exec(tc.function.name, _args(tc.function.arguments))
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        else:
            return choice.message.content or "", calls

    raise RuntimeError("超过最大轮次")


def run_anthropic(base: str, key: str, model: str) -> tuple[str, int]:
    client = anthropic.Anthropic(api_key=key, base_url=base)
    messages = [{"role": "user", "content": PROMPT}]
    calls = 0

    for _ in range(MAX_TURNS):
        resp = client.messages.create(
            model=model, messages=messages, tools=TOOLS_ANTHROPIC, max_tokens=512,
        )
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "tool_use":
            tool_results = []
            for block in resp.content:
                if block.type == "tool_use":
                    calls += 1
                    result = _exec(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})
        else:
            text = "".join(b.text for b in resp.content if hasattr(b, "text"))
            return text, calls

    raise RuntimeError("超过最大轮次")


def run_gemini(base: str, key: str, model: str) -> tuple[str, int]:
    client = genai.Client(
        api_key=key,
        http_options=gtypes.HttpOptions(
            base_url=f"{base}/",
            headers={"Authorization": f"Bearer {key}"},
        ),
    )
    tools = [gtypes.Tool(function_declarations=[
        gtypes.FunctionDeclaration(
            name="get_weather",
            description="获取指定城市的当前气温",
            parameters=gtypes.Schema(
                type=gtypes.Type.OBJECT,
                properties={"city": gtypes.Schema(type=gtypes.Type.STRING, description="城市名称")},
                required=["city"],
            ),
        ),
        gtypes.FunctionDeclaration(
            name="add",
            description="计算两个整数的和",
            parameters=gtypes.Schema(
                type=gtypes.Type.OBJECT,
                properties={
                    "a": gtypes.Schema(type=gtypes.Type.INTEGER),
                    "b": gtypes.Schema(type=gtypes.Type.INTEGER),
                },
                required=["a", "b"],
            ),
        ),
    ])]

    contents = [gtypes.Content(role="user", parts=[gtypes.Part.from_text(text=PROMPT)])]
    calls = 0

    for _ in range(MAX_TURNS):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=gtypes.GenerateContentConfig(tools=tools, max_output_tokens=512),
        )
        candidate = response.candidates[0]
        contents.append(candidate.content)

        fc_parts = [p for p in candidate.content.parts if p.function_call]
        if fc_parts:
            fn_responses = []
            for p in fc_parts:
                fc = p.function_call
                calls += 1
                result = _exec(fc.name, dict(fc.args))
                fn_responses.append(gtypes.Part.from_function_response(
                    name=fc.name, response={"result": result},
                ))
            contents.append(gtypes.Content(role="user", parts=fn_responses))
        else:
            text = "".join(
                p.text for p in candidate.content.parts if hasattr(p, "text") and p.text
            )
            return text, calls

    raise RuntimeError("超过最大轮次")


def run_responses(base: str, key: str, model: str) -> tuple[str, int]:
    client = OpenAI(api_key=key, base_url=f"{base}/v1")
    input_items: list = [{"role": "user", "content": PROMPT}]
    calls = 0

    for _ in range(MAX_TURNS):
        response = client.responses.create(
            model=model,
            input=input_items,
            tools=TOOLS_RESPONSES,
            max_output_tokens=512,
        )

        fc_items = [o for o in response.output if o.type == "function_call"]
        if fc_items:
            for fc in fc_items:
                calls += 1
                result = _exec(fc.name, _args(fc.arguments))
                input_items.append({
                    "type": "function_call",
                    "call_id": fc.call_id,
                    "name": fc.name,
                    "arguments": fc.arguments,
                })
                input_items.append({
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": result,
                })
        else:
            text = "".join(
                c.text
                for o in response.output if o.type == "message"
                for c in o.content if c.type == "output_text"
            )
            return text, calls

    raise RuntimeError("超过最大轮次")


# ── 单次测试封装 ──────────────────────────────────────────────────────────────

RUNNERS = [
    ("OpenAI   ", run_openai),
    ("Anthropic", run_anthropic),
    ("Gemini   ", run_gemini),
    ("Responses", run_responses),
]


def run_one(label: str, fn, base: str, key: str, model: str) -> bool:
    print(f"  [{label}] ", end="", flush=True)
    t0 = time.time()
    try:
        text, calls = fn(base, key, model)
        contains_sum = str(EXPECTED_SUM) in text
        ok = calls >= 2 and contains_sum
        mark = PASS if ok else FAIL
        snippet = text.replace("\n", " ")[:80]
        print(f"{mark}  calls={calls}  sum_in_answer={contains_sum}  ({time.time()-t0:.1f}s)")
        print(f"      → {snippet}")
        return ok
    except Exception as e:
        msg = str(e).replace("\n", " ")[:160]
        print(f"{FAIL}  {type(e).__name__}: {msg}  ({time.time()-t0:.1f}s)")
        return False


# ── 主流程 ────────────────────────────────────────────────────────────────────

all_results: dict[str, list[tuple[str, bool]]] = {}

for target in TARGETS:
    lbl   = target["label"]
    base  = target["base"]
    key   = target["key"]
    model = target["model"]

    print("\n" + "=" * 72)
    print(f"  目标 : {lbl}")
    print(f"  地址 : {base}   模型 : {model}")
    print("=" * 72)

    target_results: list[tuple[str, bool]] = []
    for runner_label, runner_fn in RUNNERS:
        ok = run_one(runner_label, runner_fn, base, key, model)
        target_results.append((runner_label.strip(), ok))

    all_results[lbl] = target_results

# ── 汇总对比 ──────────────────────────────────────────────────────────────────

print("\n" + "=" * 72)
print("  汇总对比")
print("=" * 72)

labels = [t["label"] for t in TARGETS]
col_w  = 26

header = f"  {'测试项':<14}" + "".join(f"{lb:<{col_w}}" for lb in labels)
print(header)
print("  " + "─" * (14 + col_w * len(labels)))

for name, _ in all_results[labels[0]]:
    row = f"  {name:<14}"
    for lb in labels:
        ok = next((o for n, o in all_results[lb] if n == name), None)
        row += f"{PASS if ok else FAIL:<{col_w}}"
    print(row)

print()
for lb in labels:
    res = all_results[lb]
    passed = sum(1 for _, ok in res if ok)
    print(f"  {lb}: {passed}/{len(res)} 通过")
