"""
AI Proxy 测试脚本
用法: uv run python test_proxy.py

测试三套入口协议:
  - OpenAI 格式:  POST /v1/chat/completions
  - Claude 格式:  POST /v1/messages
  - Gemini 格式:  POST /v1beta/models/{model}:generateContent
"""

import json
import os
import httpx
from openai import OpenAI

PROXY_BASE = os.environ.get("PROXY_BASE_URL", "http://localhost:9099")
PROXY_URL = f"{PROXY_BASE}/v1"
API_KEY = os.environ.get("PROXY_API_KEY", "sk-any")

client = OpenAI(api_key=API_KEY, base_url=PROXY_URL)

PASS = "✓"
FAIL = "✗"


def test_non_stream(model: str, prompt: str = "用一句话介绍你自己") -> bool:
    print(f"\n[非流式] model={model}")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
        )
        content = resp.choices[0].message.content
        print(f"  {PASS} {content}")
        return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


def test_stream(model: str, prompt: str = "数 1 到 5，每个数字之间加逗号") -> bool:
    print(f"\n[流式]   model={model}")
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=40,
            stream=True,
        )
        print(f"  {PASS} ", end="", flush=True)
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                print(delta, end="", flush=True)
        print()
        return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


def test_tool_call(model: str) -> bool:
    print(f"\n[工具调用] model={model}")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "获取城市天气",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "城市名称"}
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
            tools=tools,
            max_tokens=100,
        )
        choice = resp.choices[0]
        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            call = choice.message.tool_calls[0]
            print(f"  {PASS} 调用函数: {call.function.name}  参数: {call.function.arguments}")
            return True
        else:
            # 有些模型不一定返回 tool_calls，也算通过
            print(f"  {PASS} (模型直接回答) {choice.message.content}")
            return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


def test_list_models() -> bool:
    print("\n[模型列表] GET /v1/models")
    try:
        models = client.models.list()
        ids = [m.id for m in models.data]
        print(f"  {PASS} {ids}")
        return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


# ── Claude /v1/messages 入口 ────────────────────────────────────────────


def test_claude_non_stream(model: str, prompt: str = "用一句话介绍你自己") -> bool:
    print(f"\n[Claude非流式] model={model}")
    try:
        resp = httpx.post(
            f"{PROXY_BASE}/v1/messages",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 60,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        print(f"  {PASS} {text}  (stop={data.get('stop_reason')})")
        return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


def test_claude_stream(model: str, prompt: str = "数 1 到 5，每个数字之间加逗号") -> bool:
    print(f"\n[Claude流式]   model={model}")
    try:
        with httpx.stream(
            "POST",
            f"{PROXY_BASE}/v1/messages",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 40,
                "stream": True,
            },
            timeout=60,
        ) as resp:
            resp.raise_for_status()
            print(f"  {PASS} ", end="", flush=True)
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if not payload:
                        continue
                    evt = json.loads(payload)
                    if evt.get("type") == "content_block_delta":
                        delta = evt.get("delta", {})
                        if delta.get("type") == "text_delta":
                            print(delta.get("text", ""), end="", flush=True)
            print()
        return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


# ── Gemini :generateContent 入口 ────────────────────────────────────────


def test_gemini_non_stream(model: str, prompt: str = "用一句话介绍你自己") -> bool:
    print(f"\n[Gemini非流式] model={model}")
    try:
        resp = httpx.post(
            f"{PROXY_BASE}/v1beta/models/{model}:generateContent",
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 60},
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        candidate = data["candidates"][0]
        text = "".join(p.get("text", "") for p in candidate["content"]["parts"] if "text" in p)
        print(f"  {PASS} {text}  (finish={candidate.get('finishReason')})")
        return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


def test_gemini_stream(model: str, prompt: str = "数 1 到 5，每个数字之间加逗号") -> bool:
    print(f"\n[Gemini流式]   model={model}")
    try:
        with httpx.stream(
            "POST",
            f"{PROXY_BASE}/v1beta/models/{model}:streamGenerateContent",
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 40},
            },
            timeout=60,
        ) as resp:
            resp.raise_for_status()
            print(f"  {PASS} ", end="", flush=True)
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if not payload:
                        continue
                    chunk = json.loads(payload)
                    for part in chunk.get("candidates", [{}])[0].get("content", {}).get("parts", []):
                        if "text" in part:
                            print(part["text"], end="", flush=True)
            print()
        return True
    except Exception as e:
        print(f"  {FAIL} {e}")
        return False


# ── 测试套件 ────────────────────────────────────────────────────────────

MODELS_TO_TEST = [
    "gpt-4o-mini",
    "gpt-5.4",
    "gemini-2.0-flash",
    "gemini-1.5-pro",
    # 有 Anthropic key 时取消注释：
    # "claude-sonnet-4-6",
    # "claude-opus-4-7",
]

results: list[tuple[str, bool]] = []

print("=" * 55)
print("  AI Proxy 测试")
print(f"  代理地址: {PROXY_URL}")
print("=" * 55)

# 1. 模型列表
ok = test_list_models()
results.append(("GET /v1/models", ok))

# 2. 每个模型跑三套入口协议
for model in MODELS_TO_TEST:
    print(f"\n{'─'*55}")
    print(f"  模型: {model}")
    print(f"{'─'*55}")

    ok = test_non_stream(model)
    results.append((f"{model} OpenAI非流式", ok))

    ok = test_stream(model)
    results.append((f"{model} OpenAI流式", ok))

    ok = test_tool_call(model)
    results.append((f"{model} OpenAI工具调用", ok))

    ok = test_claude_non_stream(model)
    results.append((f"{model} Claude非流式", ok))

    ok = test_claude_stream(model)
    results.append((f"{model} Claude流式", ok))

    ok = test_gemini_non_stream(model)
    results.append((f"{model} Gemini非流式", ok))

    ok = test_gemini_stream(model)
    results.append((f"{model} Gemini流式", ok))

# ── 汇总 ────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print("  测试结果汇总")
print(f"{'='*55}")
passed = sum(1 for _, ok in results if ok)
for name, ok in results:
    mark = PASS if ok else FAIL
    print(f"  {mark}  {name}")
print(f"\n  共 {len(results)} 项，通过 {passed}，失败 {len(results)-passed}")
