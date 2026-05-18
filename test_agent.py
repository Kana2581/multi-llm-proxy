"""
LangChain Agent 测试 —— 多目标对比

用法: uv run python test_agent.py

对每个目标跑 4 种 LangChain 客户端:
  ChatOpenAI               → POST /v1/chat/completions
  ChatAnthropic            → POST /v1/messages
  ChatGoogleGenerativeAI   → POST /v1beta/models/{model}:generateContent
  ChatOpenAI (responses)   → POST /v1/responses

每次跑一个完整 react agent 循环:
  user prompt → get_weather(北京) → get_weather(上海) → add → 最终答案
"""

import os
import time

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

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

CITY_TEMPS = {
    "北京": 18, "Beijing": 18,
    "上海": 22, "Shanghai": 22,
}
EXPECTED_SUM = 40

PROMPT = (
    "请先调用 get_weather 工具分别查询北京和上海今天的气温，"
    "然后调用 add 工具把两个气温数值加在一起，最后告诉我总和是多少摄氏度。"
)


@tool
def get_weather(city: str) -> str:
    """获取指定城市的当前气温（摄氏度）。"""
    temp = CITY_TEMPS.get(city)
    if temp is None:
        return f"{city}: 数据不可用"
    return f"{city}今天气温 {temp} 摄氏度"


@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


TOOLS = [get_weather, add]


def _flatten_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(p.get("text", ""))
            else:
                parts.append(str(p))
        return " ".join(parts)
    return str(content)


def run_one(label: str, llm) -> bool:
    print(f"  [{label}] ", end="", flush=True)
    t0 = time.time()
    try:
        agent = create_agent(llm, TOOLS)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": PROMPT}]},
            config={"recursion_limit": 12},
        )
        msgs = result["messages"]

        tool_calls   = sum(len(getattr(m, "tool_calls", []) or []) for m in msgs)
        tool_results = sum(1 for m in msgs if m.__class__.__name__ == "ToolMessage")
        final_text   = _flatten_content(msgs[-1].content)
        contains_sum = str(EXPECTED_SUM) in final_text

        ok = tool_calls >= 2 and tool_results >= 2 and contains_sum
        mark = PASS if ok else FAIL
        elapsed = time.time() - t0
        snippet = final_text.replace("\n", " ")[:80]
        print(f"{mark}  calls={tool_calls} results={tool_results} sum_in_answer={contains_sum} ({elapsed:.1f}s)")
        print(f"      → {snippet}")
        return ok
    except Exception as e:
        elapsed = time.time() - t0
        msg = str(e).replace("\n", " ")[:160]
        print(f"{FAIL}  {type(e).__name__}: {msg} ({elapsed:.1f}s)")
        return False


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

    ok = run_one("OpenAI   ", ChatOpenAI(model=model, base_url=f"{base}/v1", api_key=key, temperature=0))
    target_results.append(("OpenAI入口", ok))

    ok = run_one("Anthropic", ChatAnthropic(model=model, anthropic_api_url=base, api_key=key, temperature=0))
    target_results.append(("Anthropic入口", ok))

    ok = run_one("Gemini   ", ChatGoogleGenerativeAI(model=model, base_url=base, google_api_key=key, temperature=0))
    target_results.append(("Gemini入口", ok))

    ok = run_one("Responses", ChatOpenAI(model=model, base_url=f"{base}/v1", api_key=key, temperature=0, use_responses_api=True))
    target_results.append(("Responses入口", ok))

    all_results[lbl] = target_results

# ── 汇总对比 ──────────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("  汇总对比")
print("=" * 72)

labels = [t["label"] for t in TARGETS]
col_w  = 26

header = f"  {'测试项':<18}" + "".join(f"{lb:<{col_w}}" for lb in labels)
print(header)
print("  " + "─" * (18 + col_w * len(labels)))

for name, _ in all_results[labels[0]]:
    row = f"  {name:<18}"
    for lb in labels:
        ok = next((o for n, o in all_results[lb] if n == name), None)
        row += f"{PASS if ok else FAIL:<{col_w}}"
    print(row)

print()
for lb in labels:
    res = all_results[lb]
    passed = sum(1 for _, ok in res if ok)
    print(f"  {lb}: {passed}/{len(res)} 通过")
