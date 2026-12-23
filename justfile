check:
    uv run ruff check
    uv run ruff format --check
    uv run ty check
    uv run pytest -q --cov=bloomset --cov-report=term-missing --cov-report=lcov --cov-fail-under=80

build:
    uv build
