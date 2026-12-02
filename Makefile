.PHONY: install api train lint format test check build up down 

install:
	uv sync

api:
	uv run uvicorn mini_mlopscourse_project.main:app --reload --port 8000

train:
	uv run python -m mini_mlops.main

lint:
	uv run ruff check . --fix

format:
	uv run ruff format .

test:
	uv run pytest -v

check: lint format

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down