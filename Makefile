.PHONY: setup lint format type test test-all serve clean

setup:
	uv sync --all-extras
	@echo "Environment ready. Activate with: source .venv/bin/activate"

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

type:
	uv run mypy src

test:
	uv run pytest -m unit

test-all:
	uv run pytest

serve:
	uv run uvicorn rag_platform.api:app --reload --host 0.0.0.0 --port 8000

clean:
	rm -rf .venv build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
