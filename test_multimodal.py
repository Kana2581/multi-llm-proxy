"""
多模态图像识别测试 —— 通过 proxy 三套入口让模型描述同一张图

用法: uv run python test_multimodal.py

测试矩阵: 4 个 model × 3 种 LangChain 客户端

  ChatOpenAI               → /v1/chat/completions    (image_url 直传 URL)
  ChatAnthropic            → /v1/messages            (Claude image block, source.type=url)
  ChatGoogleGenerativeAI   → /v1beta/models/...      (Gemini inlineData base64)

每个客户端会按自己的协议把同一张图编进请求体，proxy 负责把请求翻成
OpenAI IR 转给上游。
"""

import os
import time

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

PROXY_BASE = os.environ.get("PROXY_BASE_URL", "http://localhost:9099")
DUMMY_KEY = "sk-not-checked-by-proxy"

# 可通过 TEST_IMAGE_URL 环境变量替换为任意可公开访问的图片 URL
IMAGE_URL = os.environ.get(
    "TEST_IMAGE_URL",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/481px-Cat03.jpg",
)
PROMPT_TEXT = "请用一两句话描述这张图片里你看到了什么。"

# 用逗号分隔的模型列表，例: TEST_MODELS=gpt-4o,gemini-2.0-flash
MODELS = os.environ.get("TEST_MODELS", "gpt-4o").split(",")

# 通过即可：模型描述里出现以下任一关键词就算认出图像内容
EXPECTED_KEYWORDS = ["猫", "cat", "动物", "animal", "毛", "爪", "眼", "灰", "橙"]

PASS = "✓"
FAIL = "✗"


def make_message() -> HumanMessage:
    return HumanMessage(content=[
        {"type": "text", "text": PROMPT_TEXT},
        {"type": "image_url", "image_url": {"url": IMAGE_URL}},
    ])


def make_openai(model: str):
    return ChatOpenAI(
        model=model,
        base_url=f"{PROXY_BASE}/v1",
        api_key=DUMMY_KEY,
        temperature=0,
    )


def make_anthropic(model: str):
    return ChatAnthropic(
        model=model,
        anthropic_api_url=PROXY_BASE,
        api_key=DUMMY_KEY,
        temperature=0,
        max_tokens=300,
    )


def make_gemini(model: str):
    return ChatGoogleGenerativeAI(
        model=model,
        base_url=PROXY_BASE,
        google_api_key=DUMMY_KEY,
        temperature=0,
    )


def _flatten(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") if isinstance(p, dict) else str(p)
            for p in content
        )
    return str(content)


def run_one(label: str, llm) -> bool:
    print(f"  [{label}] ", end="", flush=True)
    t0 = time.time()
    try:
        resp = llm.invoke([make_message()])
        text = _flatten(resp.content)
        elapsed = time.time() - t0
        hit = next((k for k in EXPECTED_KEYWORDS if k in text), None)
        ok = hit is not None
        mark = PASS if ok else FAIL
        snippet = text.replace("\n", " ")[:100]
        print(f"{mark}  keyword={hit!r} ({elapsed:.1f}s)")
        print(f"      → {snippet}")
        return ok
    except Exception as e:
        elapsed = time.time() - t0
        msg = str(e).replace("\n", " ")[:200]
        print(f"{FAIL}  {type(e).__name__}: {msg} ({elapsed:.1f}s)")
        return False


results: list[tuple[str, bool]] = []

print("=" * 72)
print("  多模态图像识别测试")
print(f"  代理地址: {PROXY_BASE}")
print(f"  图片:    {IMAGE_URL}")
print("=" * 72)

for model in MODELS:
    print(f"\n模型: {model}")
    print("-" * 72)
    results.append((f"{model:20s} OpenAI入口    ", run_one("OpenAI   ", make_openai(model))))
    results.append((f"{model:20s} Anthropic入口 ", run_one("Anthropic", make_anthropic(model))))
    results.append((f"{model:20s} Gemini入口    ", run_one("Gemini   ", make_gemini(model))))

print("\n" + "=" * 72)
print("  汇总")
print("=" * 72)
passed = sum(1 for _, ok in results if ok)
for name, ok in results:
    print(f"  {PASS if ok else FAIL}  {name}")
print(f"\n  共 {len(results)} 项，通过 {passed}，失败 {len(results) - passed}")
