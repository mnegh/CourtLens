SHELL := /bin/bash
export PATH := $(HOME)/.local/bin:$(PATH)

.PHONY: dev api worker web install test

install:
	uv sync --extra dev
	cd web && npm install

api:
	uv run uvicorn courtlens.main:app --reload --reload-dir server/courtlens --timeout-graceful-shutdown 2 --port 8008

worker:
	uv run python -m courtlens.worker

web:
	cd web && npm run dev

# Run api + worker + web dev server together; Ctrl-C stops all.
dev:
	$(MAKE) -j3 api worker web

test:
	uv run pytest -q
