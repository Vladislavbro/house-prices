.PHONY: lint format test check data runs clean

lint:
	uv run ruff format --check
	uv run ruff check

format:
	uv run ruff check --fix
	uv run ruff format

test:
	uv run pytest

check: lint test

data:
	uv run python house_prices/dataset.py

runs:
	uv run main.py runs

clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete
