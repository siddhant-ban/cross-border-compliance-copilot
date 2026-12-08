# Sovereign Canadian Cross-Border Compliance Copilot

A sovereign, cloud-native RAG and deterministic trade-compliance platform for **CBSA**, **CUSMA**, and **GAC** export/import deal packets.

## Sovereign Architecture

- **Stateless CPU `web` (`FastAPI` + `HTMX`) & `worker` (`PostgreSQL FOR UPDATE SKIP LOCKED`):** Communicate strictly across three 12-factor seams (`ObjectStore`, `EmbeddingRerankPort`, `LlmPort`) with zero LangChain dependencies and native `qdrant-client` (`AsyncQdrantClient`).
- **Out-of-process GPU `model-service`:** Hosts `BAAI/bge-m3` (dense 1024-d + Murmur3 sparse) and `BAAI/bge-reranker-v2-m3` in `fp16` (~2.3 GB base VRAM, micro-batched for a 6 GB RTX 3060).
- **Strict Deal-Packet Isolation (RF-2):** Uploaded deal packets live only in `ObjectStore` (`sessions/{id}/...`) and PostgreSQL session tables—never in Qdrant. `DELETE /api/v1/sessions/{id}` hard-purges both stores.
- **Zero False-Clearance Guard (`CitationVerifier`):** Four-state verdicts (`PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `REQUIRES_EXPERT_RULING`). Unverified LLM `PASS`/`FAIL` claims or ambiguous encryption facts deterministically downgrade to `INSUFFICIENT_EVIDENCE`.
- **Fail-Closed Sovereignty (`SOVEREIGN_MODE=enclave`):** Forces offline HuggingFace/telemetry env flags and raises `SovereigntyViolationError` before any Cohere SDK client or socket is created.
- **UPL Boundary:** Every HTTP response includes `X-Compliance-Disclaimer`, and all reports/views embed the standardized non-legal-advice notice.

## Quickstart (Local `uv`, Python 3.12)

```powershell
# 1. Sync dependencies (Python 3.12 pinned in .python-version)
uv sync --python 3.12

# 2. Run static checks & $0 offline unit/integration test suite
uv run ruff check src tests scripts
uv run mypy --strict src
uv run pytest -v --tb=short
```

## Docker Compose Stack

```powershell
cp .env.example .env

# Start stateful backing stores & GPU model-service
docker compose up -d postgres qdrant minio model-service

# Apply migrations, ingest regulatory corpus, and run 3-layer evals + CI gate
uv run alembic upgrade head
uv run compliance-cli ingest --profile bge_m3
uv run compliance-cli eval run --profile bge_m3 --include-drift
uv run compliance-cli eval gate --max-false-clearance 0.0

# Start full web + worker stack (http://localhost:8000 and http://localhost:8000/ui/evals)
docker compose up -d --build
```

## CLI & API Endpoints

- `compliance-cli ingest --profile bge_m3` — Ingest 16-document CBSA/CUSMA/GAC seed corpus into Qdrant + PostgreSQL.
- `compliance-cli worker [--once]` — Run the `SKIP LOCKED` background job worker (`packet_audit`, `corpus_ingest`, `eval_run`).
- `compliance-cli audit <packet_dir>` — Ephemeral CLI audit of a local deal-packet directory.
- `compliance-cli eval run [--include-drift]` / `eval diff` / `eval gate` — Execute 3-layer evals, drift checks (`snap-v1 -> snap-v2`), and release gate.
- Web & API: `GET /`, `POST /api/v1/sessions` (`202`), `GET /api/v1/sessions/{id}`, `GET /ui/sessions/{id}/status`, `POST /api/v1/sessions/{id}/qa`, `DELETE /api/v1/sessions/{id}`, `GET /api/v1/evals/runs`, `GET /api/v1/evals/diff`, `GET /ui/evals`, `GET /healthz`, `GET /readyz`.
