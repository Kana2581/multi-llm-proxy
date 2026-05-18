"""
OpenAI Responses API 内置工具测试

用法: uv run python test_builtin_tools.py

测试 LangChain ChatOpenAI(output_version="responses/v1") + 内置工具
是否能通过代理转发。

内置工具走 /v1/responses 端点，代理对其行为：
  - 内置工具 (web_search / file_search / ...) → 静默跳过，请求正常完成（模型不使用该工具）
  - 自定义 function 工具              → 正常工作（转成 Chat Completions）
"""

import os
import time
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

PROXY_BASE = os.environ.get("PROXY_BASE_URL", "http://localhost:9099")
DUMMY_KEY = "sk-not-checked-by-proxy"
MODEL = os.environ.get("PROXY_MODEL", "gpt-4o")

PASS = "✓"
FAIL = "✗"


def make_responses_client() -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL,
        base_url=f"{PROXY_BASE}/v1",
        api_key=DUMMY_KEY,
        temperature=0,
        # 让 LangChain 走 /v1/responses 而不是 /v1/chat/completions
        output_version="responses/v1",
    )


def run_case(label: str, llm, prompt: str) -> bool:
    print(f"  [{label}] ", end="", flush=True)
    t0 = time.time()
    try:
        resp = llm.invoke(prompt)
        elapsed = time.time() - t0
        text = str(resp.content).replace("\n", " ")[:80]
        print(f"{PASS}  ({elapsed:.1f}s)  → {text}")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        msg = str(e).replace("\n", " ")[:200]
        print(f"{FAIL}  {type(e).__name__}: {msg} ({elapsed:.1f}s)")
        return False


# ─── 内置工具类型（Responses API 原生支持，代理不支持）────────────────────────

BUILTIN_TOOLS = [
    "web_search_preview",          # LangChain 文档示例用的类型
    "web_search",
    "file_search",
    "code_interpreter",
    "computer_use_preview",
    "image_generation",
]

# ─── 自定义 function 工具（经 /v1/responses 转发，代理应当支持）────────────────

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


results: list[tuple[str, bool, bool]] = []   # (label, ok, expected_ok)

print("=" * 72)
print("  Responses API 内置工具 vs 自定义工具 测试")
print(f"  代理地址: {PROXY_BASE}   模型: {MODEL}")
print("=" * 72)

# ── 1. 内置工具（预期 PASS — 代理静默跳过，模型正常回答）──────────────────────
print("\n内置工具（预期 PASS — 代理静默跳过，模型正常回答）:")
print("-" * 72)
for tool_type in BUILTIN_TOOLS:
    llm = make_responses_client().bind_tools([{"type": tool_type}])
    ok = run_case(tool_type, llm, "今天有什么值得关注的新闻？")
    results.append((tool_type, ok, True))   # expected_ok=True

# ── 2. 自定义 function 工具经 /v1/responses（预期 PASS）──────────────────────
print("\n自定义 function 工具经 /v1/responses（预期 PASS）:")
print("-" * 72)
llm_with_fn = make_responses_client().bind_tools([add])
ok = run_case("custom add()", llm_with_fn, "用 add 工具算一下 17 加 25 等于多少")
results.append(("custom add() via responses", ok, True))

# ── 3. 不带 output_version 的普通 Chat Completions（基准对照）─────────────────
print("\n普通 Chat Completions 基准（无 output_version，预期 PASS）:")
print("-" * 72)
baseline = ChatOpenAI(
    model=MODEL,
    base_url=f"{PROXY_BASE}/v1",
    api_key=DUMMY_KEY,
    temperature=0,
)
ok = run_case("/v1/chat/completions plain", baseline, "你好，简短回复一句话")
results.append(("/v1/chat/completions plain", ok, True))

# ─── 汇总 ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("  汇总")
print("=" * 72)
print(f"  {'状态':<4}  {'预期':<8}  {'说明'}")
print(f"  {'-'*4}  {'-'*8}  {'-'*40}")
for name, ok, exp in results:
    mark = PASS if ok else FAIL
    exp_str = "PASS" if exp else "FAIL"
    surprise = "  ← 意外!" if ok != exp else ""
    print(f"  {mark}     {exp_str:<8}  {name}{surprise}")

unexpected = [(n, ok) for n, ok, exp in results if ok != exp]
if unexpected:
    print(f"\n  ⚠ {len(unexpected)} 项结果与预期不符，请检查")
else:
    print("\n  所有结果与预期一致")
