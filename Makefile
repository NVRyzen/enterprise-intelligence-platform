.PHONY: install env seed run mcp test lint format eval eval-e2e docker

install:
	uv venv --python 3.12 .venv && uv pip install -e ".[dev]"

env:
	.venv/bin/python scripts/init_env.py

seed:
	.venv/bin/python -m eip.seed

run:
	.venv/bin/uvicorn eip.main:create_app --factory --reload --port 8000

mcp:
	.venv/bin/eip-mcp --transport streamable-http --port 8001

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests

format:
	.venv/bin/ruff format src tests && .venv/bin/ruff check --fix src tests

eval:
	.venv/bin/python -m eip.evaluation.run_eval --mode retrieval

eval-e2e:
	.venv/bin/python -m eip.evaluation.run_eval --mode e2e --limit 10

docker:
	docker compose up --build
