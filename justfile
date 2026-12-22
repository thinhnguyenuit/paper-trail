lint:
    uv run ruff check --fix . && uv run ruff format .

ty:
    uv run ty check .

test:
    uv run pytest --cov --cov-report=term-missing --cov-fail-under=90

