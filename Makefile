UV ?= uv

.PHONY: install test lint run-api

install:
	$(UV) sync --extra dev

test:
	$(UV) run pytest -v

lint:
	$(UV) run ruff check .

# Expects FastAPI application entrypoint at backend/api/main.py
run-api:
	$(UV) run uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload
