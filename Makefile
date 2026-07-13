.PHONY: install ingest run score ui test lint validate format docker-build docker-run

install:
	uv sync

ingest:
	uv run issue-eval ingest

# make run MODEL=openai-gpt-oss-20b CONCURRENCY=8
run:
	uv run issue-eval run --model $(MODEL) $(if $(CONCURRENCY),--concurrency $(CONCURRENCY),) $(if $(LIMIT),--limit $(LIMIT),)

# make score RUN=runs/xxx.jsonl
score:
	uv run issue-eval score --run $(RUN)

ui:
	uv run streamlit run app/streamlit_app.py

test:
	uv run --extra dev pytest

lint:
	uv run --extra dev ruff check src app tests

# Release gate: fail unless runs/ holds only complete full_corpus runs (run before packaging).
validate:
	uv run python scripts/validate_release.py

format:
	uv run --extra dev ruff format src app tests

docker-build:
	docker build -t issue-eval .

docker-run:
	docker run --rm -p 8501:8501 --env-file .env issue-eval
