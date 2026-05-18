# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python FastAPI proxy that exposes OpenAI-, Anthropic Claude-, and Gemini-compatible endpoints. Core entry points live at the repository root:

- `main.py`: FastAPI app, HTTP routes, streaming responses, and server startup.
- `router.py`: model-to-provider adapter selection.
- `models.py`: Pydantic request/response schemas for supported protocols.
- `config.py` and `config.yaml`: runtime model/provider configuration.
- `adapters/`: provider clients (`claude.py`, `gemini.py`, `ollama.py`, plus shared `base.py`).
- `converters/`: protocol conversion and streaming helpers.
- `test_*.py`: executable integration test scripts. There is no separate `tests/` package yet.

Avoid committing generated artifacts such as `__pycache__/`, `.venv/`, and runtime logs (`proxy*.log`).

## Build, Test, and Development Commands

- `uv venv .venv`: create the local Python environment.
- `uv pip install -r requirements.txt`: install FastAPI, Uvicorn, HTTPX, Pydantic, and YAML dependencies.
- `uv run python main.py`: start the proxy using `config.yaml`; the configured default port is `9099`.
- `docker compose up --build`: build and run the containerized proxy with `config.yaml` mounted into `/app`.
- `uv run python test_proxy.py`: run integration checks for `/v1/models`, `/v1/chat/completions`, `/v1/messages`, and Gemini routes.
- `uv run python test_responses.py`: run `/v1/responses` integration checks.

The integration scripts expect a running proxy and configured upstream credentials.

## Coding Style & Naming Conventions

Use Python 3.12-compatible code, 4-space indentation, and type hints where practical. Keep Pydantic schemas in `models.py`, provider-specific behavior in `adapters/`, and request/response translation logic in `converters/`. Name test scripts `test_<feature>.py`; name converter modules by direction, such as `from_claude.py` or `to_gemini.py`.

## Testing Guidelines

Tests are currently script-based integration tests, not pytest fixtures. Add focused assertions near the relevant protocol script, and keep model lists explicit so contributors can control upstream cost and availability. For route or conversion changes, run the matching script plus any cross-protocol script affected by shared models or streaming behavior.

## Commit & Pull Request Guidelines

Recent commits use short, imperative, lowercase messages, for example `fix Dockerfile and add docker-compose` and `accept tool type 'custom' from Codex in /v1/responses`. Follow that style. Pull requests should describe the affected endpoint or adapter, list manual test commands run, mention config changes, and include sample request/response snippets when behavior changes.

## Security & Configuration Tips

Do not add real API keys, tokens, or provider secrets to commits. Prefer environment variables in `config.yaml` using `${VAR_NAME}`; `config.py` expands them at load time. Treat logs as sensitive because prompts, responses, and upstream errors may appear there.
