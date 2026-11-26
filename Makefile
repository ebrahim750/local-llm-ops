.PHONY: help install test lint fmt bench clean

help: ## Show targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create the venv and install with dev extras
	uv venv --python 3.12
	uv pip install -e ".[dev]"

test: ## Run the test suite
	python -m pytest

lint: ## Lint with ruff
	ruff check src tests

fmt: ## Format with ruff
	ruff format src tests

bench: ## Run a benchmark (make bench CONFIG=configs/models.yaml)
	python -m llmops bench --config $(CONFIG) --out results/

clean: ## Remove caches and results
	rm -rf .pytest_cache .ruff_cache results
