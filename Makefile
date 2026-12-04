.PHONY: install mlflow api train lint format test locust coverage check build up down 

install:
	uv sync

mlflow:
	uv run mlflow server \
		--host 127.0.0.1 \
		--port 5000 \
		--backend-store-uri sqlite:///mlflow.db \
		--artifacts-destination ./mlartifacts

api:
	uv run uvicorn mini_mlopscourse_project.main:app --reload --port 8000

train:
	uv run python -m mini_mlops.main

lint:
	uv run ruff check . --fix

format:
	uv run ruff format .

test:
	RUN_LIVE_MLFLOW=1 uv run pytest -v

locust:
	uv run locust --host http://localhost:8000

coverage:
	RUN_LIVE_MLFLOW=1 uv run pytest --cov --cov-report=term-missing

check: lint format

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down