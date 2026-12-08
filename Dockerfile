# Stateless CPU image for web (FastAPI/HTMX) and worker (PostgreSQL SKIP LOCKED)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock .python-version README.md alembic.ini ./
COPY alembic ./alembic
COPY src ./src
COPY data ./data
COPY scripts ./scripts

# Install CPU-only PyTorch wheels so docling does not pull multi-GB CUDA libraries
RUN uv pip install --system --no-cache \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    .

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn compliance_copilot.api.app:app --host 0.0.0.0 --port 8000"]
