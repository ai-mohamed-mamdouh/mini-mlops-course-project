FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install uv \
    && uv sync --frozen

COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000

RUN useradd --create-home --uid 10001 appuser

USER appuser

CMD ["uv", "run", "uvicorn", "mini_mlopscourse_project.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]