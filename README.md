# ai-proxy

**一个轻量级 AI 协议代理 / A lightweight AI protocol proxy**

---

## 简介 / Overview

**中文**

ai-proxy 是一个基于 FastAPI 的代理服务，允许客户端使用任意一种协议（OpenAI / Anthropic Claude / Google Gemini）向任意一种后端（OpenAI、Claude、Gemini、Ollama、vLLM 及其他 OpenAI 兼容服务）发起请求。模型名决定路由到哪个后端，与客户端使用的协议无关。

**English**

ai-proxy is a FastAPI-based proxy that lets clients speak any one of four protocols (OpenAI, Anthropic Claude, Google Gemini, OpenAI Responses API) while routing to any configured backend (OpenAI, Claude, Gemini, Ollama, vLLM, or any OpenAI-compatible service). The model name in the request determines the backend — independent of the client protocol.

---

## 架构 / Architecture

```
Client (any protocol)
        │
        ▼
┌───────────────────────────────────────────────┐
│                  ai-proxy                     │
│                                               │
│  POST /v1/chat/completions  (OpenAI)          │
│  POST /v1/responses         (Responses API)   │
│  POST /v1/messages          (Anthropic)       │
│  POST /v1beta/models/{m}:generateContent      │
│                             (Gemini)          │
│  GET  /v1/models                              │
│                                               │
│  converters/  ←→  internal OpenAI IR  ←→     │
│  adapters/                                    │
└───────────────────────────────────────────────┘
        │
        ▼
Backend (OpenAI / Claude / Gemini / Ollama / vLLM / ...)
```

内部统一使用 OpenAI Chat Completions 格式作为中间表示（IR）。新客户端协议只需实现 IR 转换，新后端只需实现适配器，两侧互不感知。

The internal representation (IR) is always OpenAI Chat Completions format. New client protocols only need converters; new backends only need adapters — the two sides are fully decoupled.

---

## 前置条件 / Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) — 用于包管理 / for package management

---

## 快速开始 / Quick Start

```bash
# 1. 克隆仓库
git clone https://github.com/your-org/ai-proxy.git
cd ai-proxy

# 2. 安装依赖
uv pip install -r requirements.txt

# 3. 复制配置模板
cp config.example.yaml config.yaml

# 4. 编辑 config.yaml，填入你的 API Key（或设置对应环境变量）
#    config.yaml 已被 .gitignore 排除，不会被提交
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."

# 5. 启动代理（默认端口 9099）
uv run python main.py
```

代理启动后，将任意 OpenAI 客户端的 `base_url` 指向 `http://localhost:9099/v1` 即可使用。

After startup, point any OpenAI-compatible client's `base_url` to `http://localhost:9099/v1`.

---

## 配置说明 / Configuration

配置文件为 `config.yaml`（从 `config.example.yaml` 复制）。支持 `${ENV_VAR}` 语法，启动时自动替换为环境变量值。

```yaml
port: 9099

provider_groups:
  native_openai:
    provider: openai
    api_key: "${OPENAI_API_KEY}"
    models:
      - gpt-4o
      - gpt-4o-mini

  native_claude:
    provider: claude
    api_key: "${ANTHROPIC_API_KEY}"
    models:
      - claude-sonnet-4-6

  native_gemini:
    provider: gemini
    api_key: "${GOOGLE_API_KEY}"
    models:
      - gemini-2.0-flash

  local_ollama:
    provider: ollama
    base_url: "http://localhost:11434"
    models:
      - llama3
```

`provider` 可选值：`openai`（含所有 OpenAI 兼容后端）、`claude`、`gemini`、`ollama`。

Supported `provider` values: `openai` (covers all OpenAI-compatible backends), `claude`, `gemini`, `ollama`.

---

## API 端点参考 / API Reference

| 端点 / Endpoint | 协议 / Protocol | 说明 / Notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat | 完整支持流式、工具调用 |
| `POST /v1/responses` | OpenAI Responses API | 支持工具调用；有状态特性（`store`、`background` 等）和内置工具不支持 |
| `POST /v1/messages` | Anthropic Claude | 完整支持流式、工具调用 |
| `POST /v1beta/models/{model}:generateContent` | Google Gemini | 非流式 |
| `POST /v1beta/models/{model}:streamGenerateContent` | Google Gemini | 流式 |
| `GET /v1/models` | OpenAI models list | 返回 config.yaml 中所有已注册模型 |

---

## Docker 部署 / Docker Deployment

```bash
# 构建并运行（config.yaml 通过 volume 挂载）
docker compose up --build

# 或手动
docker build -t ai-proxy .
docker run -p 9099:9099 -v $(pwd)/config.yaml:/app/config.yaml ai-proxy
```

`config.yaml` 以 volume 挂载进容器，镜像本身不含任何密钥。

`config.yaml` is mounted as a volume — the image contains no secrets.

---

## 运行测试 / Running Tests

测试脚本为集成测试，需要先启动代理。通过环境变量控制目标地址、API Key 和模型。

Integration tests require a running proxy. Configure via environment variables:

```bash
# 设置环境变量
export PROXY_BASE_URL="http://localhost:9099"
export PROXY_API_KEY="sk-any"       # 代理本身不验证 Key
export PROXY_MODEL="gpt-4o"         # 使用 config.yaml 中已注册的模型名

# 启动代理
uv run python main.py &

# 运行各测试脚本
uv run python tests/test_proxy.py          # OpenAI SDK：非流式 / 流式 / 工具调用
uv run python tests/test_agent.py          # LangChain react agent，多协议对比
uv run python tests/test_native_agent.py   # 原生 SDK agent，多协议对比
uv run python tests/test_gateway.py        # 四种协议全量连通性验证
uv run python tests/test_multimodal.py     # 图片输入，三种客户端
uv run python tests/test_responses.py      # /v1/responses 端点
uv run python tests/test_builtin_tools.py  # 内置工具拒绝验证
```

---

## 扩展 / Extending

**新增模型**：在 `config.yaml` 的 `provider_groups` 下对应组添加模型名，无需改代码。

**新增后端协议**：在 `adapters/` 新增适配器类（继承 `BaseAdapter`），在 `converters/` 新增格式转换函数，并在 `router.py` 的 `_PROVIDER_MAP` 注册。

**Adding a model**: add the model name to the relevant group in `config.yaml` — no code change needed.

**Adding a new backend protocol**: add an adapter in `adapters/` (extend `BaseAdapter`), converters in `converters/`, and register in `router.py`'s `_PROVIDER_MAP`.

详细架构说明见 [`AGENTS.md`](AGENTS.md)。 / See [`AGENTS.md`](AGENTS.md) for full architecture details.

---

## 贡献 / Contributing

欢迎 PR 和 Issue。请遵守以下规范：

- **不要**将真实 API Key 提交到仓库，使用 `${ENV_VAR}` 占位符
- 代码风格：Python 3.12，4 空格缩进，类型注解
- 提交信息：简短的祈使句，如 `fix streaming for claude tool calls`
- PR 描述中说明影响的端点、运行过的测试命令，以及示例请求/响应

We welcome PRs and issues. Please:

- **Never** commit real API keys — use `${ENV_VAR}` placeholders in `config.yaml`
- Code style: Python 3.12, 4-space indent, type hints
- Commit messages: short imperative, e.g. `fix streaming for claude tool calls`
- PR description: affected endpoint, test commands run, sample request/response when behavior changes

---

## 许可证 / License

[MIT](LICENSE)
