"""
OpenAI /v1/responses 入口集成测试
用法: uv run python test_responses.py

要求: 代理运行在 http://localhost:8000
测试场景:
  1. 非流式 — 纯文本
  2. 流式   — 纯文本
  3. 非流式 — 工具调用（两轮：function_call + function_call_output）
  4. 流式   — 工具调用
  5. 拒绝无效请求（stateful 字段）
  6. 拒绝内置工具类型
"""
import json
import os
import httpx

PROXY_BASE = os.environ.get("PROXY_BASE_URL", "http://localhost:9099")
URL = f"{PROXY_BASE}/v1/responses"

PASS = "✓"
FAIL = "✗"

# 用逗号分隔的模型列表，例: TEST_MODELS=gpt-4o,gpt-4o-mini
MODELS_TO_TEST = os.environ.get("TEST_MODELS", "gpt-4o").split(",")

WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "获取城市实时天气",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "城市名称"},
        },
        "required": ["city"],
    },
}

results: list[tuple[str, bool]] = []


# ── helpers ─────────────────────────────────────────────────────────────────


def _post(body: dict, timeout: int = 60) -> httpx.Response:
    return httpx.post(URL, json=body, timeout=timeout)


def _record(name: str, ok: bool):
    mark = PASS if ok else FAIL
    print(f"  {mark}  {name}")
    results.append((name, ok))


# ── 1. 非流式文本 ─────────────────────────────────────────────────────────


def test_nonstream_text(model: str) -> bool:
    print(f"\n[非流式文本] model={model}")
    try:
        resp = _post({
            "model": model,
            "input": "用一句话介绍你自己",
            "max_output_tokens": 60,
        })
        resp.raise_for_status()
        data = resp.json()

        assert data["object"] == "response", f"object={data.get('object')}"
        assert data["status"] == "completed", f"status={data.get('status')}"
        assert data["id"].startswith("resp_"), f"bad id={data.get('id')}"
        assert data["model"] == model

        output = data["output"]
        assert isinstance(output, list) and output, "output is empty"
        msg = output[0]
        assert msg["type"] == "message"
        text = "".join(c.get("text", "") for c in msg["content"] if c.get("type") == "output_text")
        print(f"  text: {text[:80]}")
        _record(f"{model} 非流式文本", True)
        return True
    except Exception as e:
        print(f"  error: {e}")
        _record(f"{model} 非流式文本", False)
        return False


# ── 2. 流式文本 ──────────────────────────────────────────────────────────


def test_stream_text(model: str) -> bool:
    print(f"\n[流式文本] model={model}")
    try:
        events: list[dict] = []
        with httpx.stream("POST", URL, json={
            "model": model,
            "input": "数 1 到 5，每个数字之间加逗号",
            "max_output_tokens": 40,
            "stream": True,
        }, timeout=60) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if raw:
                        events.append(json.loads(raw))
                elif line.startswith("event:"):
                    pass  # event: header — ignore, type is in payload

        types = [e["type"] for e in events]
        # Must start with response.created
        assert types[0] == "response.created", f"first event={types[0]}"
        # Must end with response.completed or response.incomplete
        assert types[-1] in ("response.completed", "response.incomplete"), f"last event={types[-1]}"
        # Must have some text delta
        assert any(t == "response.output_text.delta" for t in types), "no text deltas"
        # sequence_number must be monotonically increasing from 0
        seqs = [e["sequence_number"] for e in events]
        assert seqs == list(range(len(seqs))), f"sequence_number gap: {seqs}"

        text = "".join(e.get("delta", "") for e in events if e["type"] == "response.output_text.delta")
        print(f"  text: {text}")
        _record(f"{model} 流式文本", True)
        return True
    except Exception as e:
        print(f"  error: {e}")
        _record(f"{model} 流式文本", False)
        return False


# ── 3. 非流式工具调用（两轮） ─────────────────────────────────────────────


def test_nonstream_tool(model: str) -> bool:
    print(f"\n[非流式工具] model={model}")
    try:
        # Turn 1: model should return a function_call
        resp1 = _post({
            "model": model,
            "input": "北京今天天气怎么样？",
            "tools": [WEATHER_TOOL],
            "max_output_tokens": 100,
        })
        resp1.raise_for_status()
        d1 = resp1.json()

        fc_items = [o for o in d1["output"] if o["type"] == "function_call"]
        if not fc_items:
            # Some models answer directly without tool call — count as pass
            text = "".join(
                c.get("text", "")
                for o in d1["output"] if o["type"] == "message"
                for c in o.get("content", []) if c.get("type") == "output_text"
            )
            print(f"  (模型直接回答) {text[:80]}")
            _record(f"{model} 非流式工具", True)
            return True

        fc = fc_items[0]
        assert fc["name"] == "get_weather", f"unexpected name={fc['name']}"
        args = json.loads(fc["arguments"])
        print(f"  turn1 → function_call: name={fc['name']} args={args}")

        # Turn 2: provide the tool result and get final answer
        resp2 = _post({
            "model": model,
            "input": [
                {"type": "message", "role": "user", "content": "北京今天天气怎么样？"},
                {"type": "function_call", "call_id": fc["call_id"], "name": fc["name"], "arguments": fc["arguments"]},
                {"type": "function_call_output", "call_id": fc["call_id"], "output": '{"temperature": "25°C", "condition": "晴"}'},
            ],
            "tools": [WEATHER_TOOL],
            "max_output_tokens": 100,
        })
        resp2.raise_for_status()
        d2 = resp2.json()

        text2 = "".join(
            c.get("text", "")
            for o in d2["output"] if o["type"] == "message"
            for c in o.get("content", []) if c.get("type") == "output_text"
        )
        print(f"  turn2 → {text2[:80]}")
        _record(f"{model} 非流式工具", True)
        return True
    except Exception as e:
        print(f"  error: {e}")
        _record(f"{model} 非流式工具", False)
        return False


# ── 4. 流式工具调用 ──────────────────────────────────────────────────────


def test_stream_tool(model: str) -> bool:
    print(f"\n[流式工具] model={model}")
    try:
        events: list[dict] = []
        with httpx.stream("POST", URL, json={
            "model": model,
            "input": "上海今天天气如何？",
            "tools": [WEATHER_TOOL],
            "max_output_tokens": 100,
            "stream": True,
        }, timeout=60) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if raw:
                        events.append(json.loads(raw))

        types = [e["type"] for e in events]
        assert types[0] == "response.created", f"first={types[0]}"
        assert types[-1] in ("response.completed", "response.incomplete"), f"last={types[-1]}"

        seqs = [e["sequence_number"] for e in events]
        assert seqs == list(range(len(seqs))), f"sequence_number gap"

        has_fc = any(t == "response.function_call_arguments.delta" for t in types)
        has_text = any(t == "response.output_text.delta" for t in types)
        assert has_fc or has_text, "no content events at all"

        if has_fc:
            args = "".join(e.get("delta", "") for e in events if e["type"] == "response.function_call_arguments.delta")
            print(f"  function_call args delta: {args}")
        else:
            text = "".join(e.get("delta", "") for e in events if e["type"] == "response.output_text.delta")
            print(f"  (直接文本) {text}")

        _record(f"{model} 流式工具", True)
        return True
    except Exception as e:
        print(f"  error: {e}")
        _record(f"{model} 流式工具", False)
        return False


# ── 5. 拒绝 stateful 字段 ────────────────────────────────────────────────


def test_reject_stateful() -> bool:
    print("\n[拒绝 stateful 字段]")
    try:
        for field, value in [
            ("previous_response_id", "resp_abc"),
            ("store", True),
            ("background", True),
        ]:
            resp = _post({
                "model": MODELS_TO_TEST[0],
                "input": "hello",
                field: value,
            })
            assert resp.status_code == 400, f"field={field} got {resp.status_code}"
            print(f"  {PASS} {field}=... → 400")
        _record("拒绝 stateful 字段", True)
        return True
    except Exception as e:
        print(f"  error: {e}")
        _record("拒绝 stateful 字段", False)
        return False


# ── 6. 拒绝内置工具 ──────────────────────────────────────────────────────


def test_reject_builtin_tool() -> bool:
    print("\n[拒绝内置工具]")
    try:
        resp = _post({
            "model": MODELS_TO_TEST[0],
            "input": "search the web",
            "tools": [{"type": "web_search", "name": "web_search"}],
        })
        assert resp.status_code == 400, f"got {resp.status_code}"
        print(f"  {PASS} web_search → 400")
        _record("拒绝内置工具", True)
        return True
    except Exception as e:
        print(f"  error: {e}")
        _record("拒绝内置工具", False)
        return False


# ── 7. instructions 作为 system 消息 ────────────────────────────────────


def test_instructions(model: str) -> bool:
    print(f"\n[instructions] model={model}")
    try:
        resp = _post({
            "model": model,
            "instructions": "你是一个只说英文的助手，无论用户说什么语言都用英文回答。",
            "input": "你好，请介绍一下你自己",
            "max_output_tokens": 60,
        })
        resp.raise_for_status()
        data = resp.json()
        text = "".join(
            c.get("text", "")
            for o in data["output"] if o["type"] == "message"
            for c in o.get("content", []) if c.get("type") == "output_text"
        )
        print(f"  text: {text[:80]}")
        _record(f"{model} instructions", True)
        return True
    except Exception as e:
        print(f"  error: {e}")
        _record(f"{model} instructions", False)
        return False


# ── 主程序 ──────────────────────────────────────────────────────────────


print("=" * 55)
print("  /v1/responses 集成测试")
print(f"  代理地址: {URL}")
print("=" * 55)

# 协议级别的拒绝测试（不依赖具体模型）
test_reject_stateful()
test_reject_builtin_tool()

for model in MODELS_TO_TEST:
    print(f"\n{'─'*55}")
    print(f"  模型: {model}")
    print(f"{'─'*55}")

    test_nonstream_text(model)
    test_stream_text(model)
    test_nonstream_tool(model)
    test_stream_tool(model)
    test_instructions(model)

print(f"\n{'='*55}")
print("  测试结果汇总")
print(f"{'='*55}")
passed = sum(1 for _, ok in results if ok)
for name, ok in results:
    mark = PASS if ok else FAIL
    print(f"  {mark}  {name}")
print(f"\n  共 {len(results)} 项，通过 {passed}，失败 {len(results)-passed}")
