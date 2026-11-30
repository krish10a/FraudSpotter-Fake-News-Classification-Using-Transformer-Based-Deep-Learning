.PHONY: help install-local install-colab test test-cov lint format run-api run-ui clean

help:
	@echo "FraudSpotter Development Makefile"
	@echo "Commands:"
	@echo "  make install-local  - Install local development dependencies"
	@echo "  make install-colab  - Install Colab GPU training dependencies"
	@echo "  make test           - Run Pytest suite"
	@echo "  make test-cov       - Run tests with code coverage"
	@echo "  make lint           - Run linter (ruff)"
	@echo "  make format         - Format code using ruff"
	@echo "  make run-api        - Start FastAPI backend locally"
	@echo "  make run-ui         - Start React/Vite frontend locally"
	@echo "  make clean          - Clean temporary caches and build artifacts"

install-local:
	pip install -r requirements-local.txt

install-colab:
	pip install -r requirements-colab.txt

test:
	pytest tests/ backend/tests/ -v

test-cov:
	pytest tests/ backend/tests/ -v --cov=src/fraudspotter --cov-report=term-missing

lint:
	ruff check .

format:
	ruff format .

run-api:
	uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

run-ui:
	cd frontend && npm run dev

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf .coverage htmlcov/

