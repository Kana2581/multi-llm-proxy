"""
网关连通性验证 —— 四套协议，支持多目标
用法: uv run python test_gateway.py

测试协议:
  1. OpenAI    POST /v1/chat/completions      非流式 / 流式 / 工具调用
  2. Claude    POST /v1/messages              非流式 / 流式
  3. Gemini    POST /v1beta/models/{m}:...    非流式 / 流式
  4. Responses POST /v1/responses             非流式 / 流式 / 工具调用
"""

import json
import os
import time
import httpx
from openai import OpenAI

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

WEATHER_TOOL_OPENAI = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取指定城市的当前气温",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名称"}},
            "required": ["city"],
        },
    },
}

WEATHER_TOOL_RESPONSES = {
    "type": "function",
    "name": "get_weather",
    "description": "获取指定城市的当前气温",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "城市名称"}},
        "required": ["city"],
    },
}


def _elapsed(t0: float) -> str:
    return f"{time.time() - t0:.1f}s"


def _sse_lines(r):
    for line in r.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        yield json.loads(payload)


# ════════════════════════════════════════════════════════════════════════════
# 测试函数（均接收 base / key / model）
# ════════════════════════════════════════════════════════════════════════════

def test_openai_nonstream(base, key, model):
    label = "OpenAI 非流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    try:
        client = OpenAI(api_key=key, base_url=f"{base}/v1")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "用一句话介绍你自己"}],
            max_tokens=80,
        )
        text = (resp.choices[0].message.content or "").replace("\n", " ")[:120]
        print(f"    {PASS} ({_elapsed(t0)})  {text}")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_openai_stream(base, key, model):
    label = "OpenAI 流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    try:
        client = OpenAI(api_key=key, base_url=f"{base}/v1")
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "数 1 到 5，每个数字之间加逗号"}],
            max_tokens=40,
            stream=True,
        )
        chunks = 0
        print(f"    {PASS} ", end="", flush=True)
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                print(delta, end="", flush=True)
                chunks += 1
        print(f"  ({_elapsed(t0)}, {chunks} chunks)")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_openai_tool(base, key, model):
    label = "OpenAI 工具调用"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    try:
        client = OpenAI(api_key=key, base_url=f"{base}/v1")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
            tools=[WEATHER_TOOL_OPENAI],
            tool_choice="auto",
            max_tokens=120,
        )
        choice = resp.choices[0]
        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            call = choice.message.tool_calls[0]
            print(f"    {PASS} ({_elapsed(t0)})  函数={call.function.name}  参数={call.function.arguments}")
        else:
            text = (choice.message.content or "").replace("\n", " ")[:100]
            print(f"    {PASS} ({_elapsed(t0)})  模型直接回答: {text}")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_claude_nonstream(base, key, model):
    label = "Claude 非流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        r = httpx.post(
            f"{base}/v1/messages",
            headers=headers,
            json={"model": model, "messages": [{"role": "user", "content": "用一句话介绍你自己"}], "max_tokens": 80},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        text = "".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
        ).replace("\n", " ")[:120]
        print(f"    {PASS} ({_elapsed(t0)})  {text or '(空内容)'}  (stop={data.get('stop_reason')})")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_claude_stream(base, key, model):
    label = "Claude 流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        chunks = 0
        print(f"    {PASS} ", end="", flush=True)
        with httpx.stream("POST", f"{base}/v1/messages", headers=headers,
                json={"model": model, "messages": [{"role": "user", "content": "数 1 到 5，每个数字之间加逗号"}],
                      "max_tokens": 40, "stream": True},
                timeout=30) as r:
            r.raise_for_status()
            for evt in _sse_lines(r):
                if evt.get("type") == "content_block_delta":
                    delta = evt.get("delta", {})
                    if delta.get("type") == "text_delta":
                        print(delta.get("text", ""), end="", flush=True)
                        chunks += 1
        print(f"  ({_elapsed(t0)}, {chunks} chunks)")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_gemini_nonstream(base, key, model):
    label = "Gemini 非流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        r = httpx.post(
            f"{base}/v1beta/models/{model}:generateContent",
            headers=headers,
            json={"contents": [{"role": "user", "parts": [{"text": "用一句话介绍你自己"}]}],
                  "generationConfig": {"maxOutputTokens": 80}},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        candidate = data["candidates"][0]
        text = "".join(
            p.get("text", "") for p in candidate["content"]["parts"] if "text" in p
        ).replace("\n", " ")[:120]
        print(f"    {PASS} ({_elapsed(t0)})  {text}  (finish={candidate.get('finishReason')})")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_gemini_stream(base, key, model):
    label = "Gemini 流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        chunks = 0
        print(f"    {PASS} ", end="", flush=True)
        with httpx.stream("POST", f"{base}/v1beta/models/{model}:streamGenerateContent",
                headers=headers,
                json={"contents": [{"role": "user", "parts": [{"text": "数 1 到 5，每个数字之间加逗号"}]}],
                      "generationConfig": {"maxOutputTokens": 40}},
                timeout=30) as r:
            r.raise_for_status()
            for evt in _sse_lines(r):
                for part in evt.get("candidates", [{}])[0].get("content", {}).get("parts", []):
                    if "text" in part:
                        print(part["text"], end="", flush=True)
                        chunks += 1
        if chunks == 0:
            raise RuntimeError("收到 0 个文本块")
        print(f"  ({_elapsed(t0)}, {chunks} chunks)")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_responses_nonstream(base, key, model):
    label = "Responses 非流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        r = httpx.post(f"{base}/v1/responses", headers=headers,
                json={"model": model, "input": "用一句话介绍你自己", "max_output_tokens": 80},
                timeout=30)
        r.raise_for_status()
        data = r.json()
        text = "".join(
            c.get("text", "")
            for o in data.get("output", []) if o.get("type") == "message"
            for c in o.get("content", []) if c.get("type") == "output_text"
        ).replace("\n", " ")[:120]
        print(f"    {PASS} ({_elapsed(t0)})  {text}")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_responses_stream(base, key, model):
    label = "Responses 流式"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        chunks = 0
        print(f"    {PASS} ", end="", flush=True)
        with httpx.stream("POST", f"{base}/v1/responses", headers=headers,
                json={"model": model, "input": "数 1 到 5，每个数字之间加逗号",
                      "max_output_tokens": 40, "stream": True},
                timeout=30) as r:
            r.raise_for_status()
            for evt in _sse_lines(r):
                if evt.get("type") == "response.output_text.delta":
                    print(evt.get("delta", ""), end="", flush=True)
                    chunks += 1
        print(f"  ({_elapsed(t0)}, {chunks} chunks)")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


def test_responses_tool(base, key, model):
    label = "Responses 工具调用"
    t0 = time.time()
    print(f"\n  [{label}]", flush=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        r = httpx.post(f"{base}/v1/responses", headers=headers,
                json={"model": model, "input": "北京今天天气怎么样？",
                      "tools": [WEATHER_TOOL_RESPONSES], "max_output_tokens": 120},
                timeout=30)
        r.raise_for_status()
        data = r.json()
        fc_items = [o for o in data.get("output", []) if o.get("type") == "function_call"]
        if fc_items:
            fc = fc_items[0]
            print(f"    {PASS} ({_elapsed(t0)})  函数={fc['name']}  参数={fc.get('arguments','')}")
        else:
            text = "".join(
                c.get("text", "")
                for o in data.get("output", []) if o.get("type") == "message"
                for c in o.get("content", []) if c.get("type") == "output_text"
            ).replace("\n", " ")[:100]
            print(f"    {PASS} ({_elapsed(t0)})  模型直接回答: {text}")
        return label, True
    except Exception as e:
        print(f"    {FAIL} ({_elapsed(t0)})  {type(e).__name__}: {str(e)[:160]}")
        return label, False


SUITES = [
    ("OpenAI /v1/chat/completions", [test_openai_nonstream, test_openai_stream, test_openai_tool]),
    ("Claude /v1/messages",         [test_claude_nonstream, test_claude_stream]),
    ("Gemini /v1beta/models/...",   [test_gemini_nonstream, test_gemini_stream]),
    ("Responses /v1/responses",     [test_responses_nonstream, test_responses_stream, test_responses_tool]),
]

# ════════════════════════════════════════════════════════════════════════════
# 主流程：对每个目标跑完整测试套件
# ════════════════════════════════════════════════════════════════════════════

all_results: dict[str, list[tuple[str, bool]]] = {}

for target in TARGETS:
    lbl   = target["label"]
    base  = target["base"]
    key   = target["key"]
    model = target["model"]

    print("\n" + "═" * 68)
    print(f"  目标 : {lbl}")
    print(f"  地址 : {base}")
    print(f"  模型 : {model}")
    print("═" * 68)

    target_results: list[tuple[str, bool]] = []

    for suite_name, fns in SUITES:
        print(f"\n── {suite_name} {'─' * (50 - len(suite_name))}")
        for fn in fns:
            name, ok = fn(base, key, model)
            target_results.append((name, ok))

    all_results[lbl] = target_results

# ════════════════════════════════════════════════════════════════════════════
# 汇总对比
# ════════════════════════════════════════════════════════════════════════════

print("\n\n" + "═" * 68)
print("  汇总对比")
print("═" * 68)

labels = [t["label"] for t in TARGETS]
col_w  = 22

# 表头
header = f"  {'测试项':<26}" + "".join(f"{lb:<{col_w}}" for lb in labels)
print(header)
print("  " + "─" * (26 + col_w * len(labels)))

# 按测试名对齐（取第一个目标的顺序）
first_names = [name for name, _ in all_results[labels[0]]]
for name in first_names:
    row = f"  {name:<26}"
    for lb in labels:
        ok = next((o for n, o in all_results[lb] if n == name), None)
        if ok is None:
            row += f"{'N/A':<{col_w}}"
        else:
            row += f"{PASS if ok else FAIL:<{col_w}}"
    print(row)

print()
for lb in labels:
    res = all_results[lb]
    passed = sum(1 for _, ok in res if ok)
    print(f"  {lb}: {passed}/{len(res)} 通过")
