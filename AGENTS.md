# Paper Trail

Paper Trail is a FastAPI chat service for financial documents. It uses an OpenAI-compatible endpoint for replies and SQLite for completed conversation turns. Document retrieval is planned in [TASKS.md](TASKS.md).

- App code lives in `src/paper_trail/`, with chat behavior in `conversations/` and the model client in `integrations/llm/`.
- Use Python 3.15+ and `uv`. See [README.md](README.md) for local setup and the chat API contract.
- Use synthetic data for local API calls: the service has no authentication or conversation ownership checks. Tests use temporary databases and mocked model calls, so they do not need a running Ollama server.
- [CI](.github/workflows/ci.yml) checks Ruff lint and formatting, ty, and pytest with 90% minimum branch coverage.
