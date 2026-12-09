"""Wave 2 Inference & Model Service Tests (TDD): ports, sovereign guards, adapters, FastAPI."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import BaseModel, Field
from pytest_httpx import HTTPXMock

from compliance_copilot.adapters.bge_http_adapter import (
    DeterministicFakeRetrievalAdapter,
    HttpBgeM3Adapter,
)
from compliance_copilot.adapters.cohere_adapters import (
    CohereChatAdapter,
    CohereRetrievalAdapter,
)
from compliance_copilot.adapters.local_bm25 import MurmurSparseEncoder
from compliance_copilot.adapters.vllm_adapter import (
    DeterministicFallbackLlmAdapter,
    OpenAiCompatibleVllmAdapter,
    ScriptedLlmAdapter,
    resolve_llm_port,
)
from compliance_copilot.config import Settings, SovereigntyViolationError
from compliance_copilot.domain.models import RetrievalProfile, SovereignMode, VerdictStatus
from compliance_copilot.ports.llm import LlmPort, LlmResult, LlmUsage
from compliance_copilot.ports.retrieval_models import (
    EmbeddingRerankPort,
    HybridVector,
    RankedCandidate,
)
from model_service.app import BgeM3ModelEngine, ModelEngineProtocol, create_app


class _SampleFindingOutput(BaseModel):
    obligation_id: str
    verdict: VerdictStatus
    rationale: str
    citations: list[dict[str, str]] = Field(default_factory=list)


class _SimpleStructuredSchema(BaseModel):
    summary: str
    compliant: bool
    score: int


class _MockModelEngine:
    """In-memory ModelEngineProtocol double (zero torch weight downloads)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._sparse = MurmurSparseEncoder()

    def embed(self, texts: Sequence[str], is_query: bool = False) -> list[dict[str, Any]]:
        self.calls.append(("embed", (list(texts), is_query)))
        vectors: list[dict[str, Any]] = []
        for idx, text in enumerate(texts):
            dense = [0.0] * 1024
            dense[idx % 1024] = 0.8 if not is_query else 0.6
            dense[(idx + 1) % 1024] = 0.6 if not is_query else 0.8
            s_idx, s_val = self._sparse.encode(text)
            vectors.append(
                {
                    "dense": dense,
                    "sparse_indices": s_idx,
                    "sparse_values": s_val,
                }
            )
        return vectors

    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[dict[str, Any]]:
        self.calls.append(("rerank", (query, list(documents), top_n)))
        q_tokens = set(query.lower().split())
        scored: list[dict[str, Any]] = []
        for idx, doc in enumerate(documents):
            overlap = len(q_tokens & set(doc.lower().split()))
            scored.append({"index": idx, "score": float(overlap) + (0.01 * (len(documents) - idx))})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_n]

    def device_info(self) -> dict[str, Any]:
        return {
            "models_loaded": True,
            "device": "cuda:0 (mock RTX 3060)",
            "vram_allocated_mb": 2304.0,
        }


class TestMurmurSparseEncoder:
    def test_deterministic_sublinear_tf_and_bilingual_stopwords(self) -> None:
        enc_a = MurmurSparseEncoder()
        enc_b = MurmurSparseEncoder()

        stop_only = "the and of or in to for with le la les de des et pour dans sur"
        idx_stop, val_stop = enc_a.encode(stop_only)
        assert idx_stop == []
        assert val_stop == []

        text = "Royalties royalties cryptography exportation D13-4-7 and the le"
        idx1, val1 = enc_a.encode(text)
        idx2, val2 = enc_b.encode(text)

        assert idx1 == idx2
        assert val1 == val2
        assert len(idx1) == len(val1) > 0
        assert idx1 == sorted(set(idx1))
        assert all(0 <= i < 2**31 - 1 for i in idx1)
        # "royalties" appears twice -> sublinear TF weight 1 + log(2)
        assert any(math.isclose(v, 1.0 + math.log(2), rel_tol=1e-6) for v in val1)
        # single-occurrence terms -> weight 1.0
        assert any(math.isclose(v, 1.0, rel_tol=1e-6) for v in val1)


class TestSovereignCohereGuardsRF1:
    async def test_cohere_adapters_fail_closed_in_enclave_with_zero_http_calls(
        self, monkeypatch: pytest.MonkeyPatch, httpx_mock: HTTPXMock
    ) -> None:
        import cohere

        def _forbid_client(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("cohere.AsyncClientV2 must never be constructed in enclave mode")

        monkeypatch.setattr(cohere, "AsyncClientV2", _forbid_client)
        enclave = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE, cohere_api_key="k")

        with pytest.raises(SovereigntyViolationError):
            CohereRetrievalAdapter(enclave)

        with pytest.raises(SovereigntyViolationError):
            CohereChatAdapter(enclave)

        # Even if created in dev_hybrid and switched to enclave, async methods fail closed
        hybrid = Settings(
            _env_file=None, sovereign_mode=SovereignMode.DEV_HYBRID, cohere_api_key="k"
        )
        retrieval_adapter = CohereRetrievalAdapter(hybrid)
        chat_adapter = CohereChatAdapter(hybrid)

        hybrid.sovereign_mode = SovereignMode.ENCLAVE

        with pytest.raises(SovereigntyViolationError):
            await retrieval_adapter.embed_documents(["royalty valuation"])
        with pytest.raises(SovereigntyViolationError):
            await retrieval_adapter.embed_query("royalty valuation")
        with pytest.raises(SovereigntyViolationError):
            await retrieval_adapter.rerank(
                "royalty", [RankedCandidate(chunk_id="c1", score=0.5, text="royalty")], top_n=1
            )
        with pytest.raises(SovereigntyViolationError):
            await retrieval_adapter.healthcheck()
        with pytest.raises(SovereigntyViolationError):
            await chat_adapter.generate_structured("sys", "user", _SimpleStructuredSchema)

        assert httpx_mock.get_requests() == []

    async def test_cohere_adapters_work_in_dev_hybrid_with_mock_client(self) -> None:
        hybrid = Settings(
            _env_file=None,
            sovereign_mode=SovereignMode.DEV_HYBRID,
            cohere_api_key="test-key",
        )
        vec_a = [0.1] * 1024
        vec_q = [0.2] * 1024

        mock_client = AsyncMock()
        mock_client.embed.return_value = SimpleNamespace(
            embeddings=SimpleNamespace(float_=[vec_a])
        )
        mock_client.rerank.return_value = SimpleNamespace(
            results=[SimpleNamespace(index=1, relevance_score=0.92)]
        )
        mock_client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(
                content=[
                    SimpleNamespace(text='{"summary": "ok", "compliant": true, "score": 9}')
                ]
            ),
            usage=SimpleNamespace(tokens=SimpleNamespace(input_tokens=120, output_tokens=30)),
        )

        ret = CohereRetrievalAdapter(hybrid, client=mock_client)
        assert isinstance(ret, EmbeddingRerankPort)
        assert ret.profile == RetrievalProfile.COHERE_V3
        assert ret.collection_name == "compliance_cohere_v3"

        doc_vecs = await ret.embed_documents(["Mandatory software royalty"])
        assert len(doc_vecs) == 1
        assert len(doc_vecs[0].dense) == 1024
        assert len(doc_vecs[0].sparse_indices) > 0

        mock_client.embed.return_value = SimpleNamespace(
            embeddings=SimpleNamespace(float_=[vec_q])
        )
        q_vec = await ret.embed_query("royalty")
        assert q_vec.dense == vec_q

        reranked = await ret.rerank(
            "royalty",
            [
                RankedCandidate(chunk_id="c0", score=0.1, text="unrelated"),
                RankedCandidate(chunk_id="c1", score=0.2, text="royalty rule"),
            ],
            top_n=1,
        )
        assert [c.chunk_id for c in reranked] == ["c1"]
        assert math.isclose(reranked[0].score, 0.92, rel_tol=1e-6)

        chat = CohereChatAdapter(hybrid, client=mock_client)
        assert isinstance(chat, LlmPort)
        res = await chat.generate_structured("sys", "user", _SimpleStructuredSchema)
        assert res.parsed.compliant is True
        assert res.parsed.score == 9
        assert res.usage.total_tokens == 150

    async def test_whitespace_cohere_api_key_healthcheck_false_and_resolver_falls_back(
        self, httpx_mock: HTTPXMock
    ) -> None:
        hybrid_ws = Settings(
            _env_file=None,
            sovereign_mode=SovereignMode.DEV_HYBRID,
            cohere_api_key="   ",
        )
        mock_client = AsyncMock()
        ret = CohereRetrievalAdapter(hybrid_ws, client=mock_client)
        chat = CohereChatAdapter(hybrid_ws, client=mock_client)
        assert await ret.healthcheck() is False
        assert await chat.healthcheck() is False

        httpx_mock.add_exception(httpx.ConnectError("Connection refused"))
        resolved = await resolve_llm_port(hybrid_ws)
        assert isinstance(resolved, DeterministicFallbackLlmAdapter)


class TestBgeHttpAndFakeRetrievalAdapters:
    async def test_http_bge_m3_adapter_maps_embed_rerank_and_healthz(
        self, httpx_mock: HTTPXMock
    ) -> None:
        dense_doc = [0.05] * 1024
        dense_q = [0.1] * 1024

        httpx_mock.add_response(
            method="POST",
            url="http://model-service:8081/v1/embed",
            json={
                "vectors": [
                    {"dense": dense_doc, "sparse_indices": [10, 42], "sparse_values": [1.0, 1.5]}
                ]
            },
        )
        httpx_mock.add_response(
            method="POST",
            url="http://model-service:8081/v1/embed",
            json={
                "vectors": [
                    {"dense": dense_q, "sparse_indices": [42], "sparse_values": [1.0]}
                ]
            },
        )
        httpx_mock.add_response(
            method="POST",
            url="http://model-service:8081/v1/rerank",
            json={"results": [{"index": 1, "score": 0.97}, {"index": 0, "score": 0.31}]},
        )
        httpx_mock.add_response(
            method="GET",
            url="http://model-service:8081/healthz",
            json={
                "status": "ok",
                "models_loaded": True,
                "device": "cuda:0",
                "vram_allocated_mb": 2300.0,
            },
        )

        adapter = HttpBgeM3Adapter(base_url="http://model-service:8081")
        assert isinstance(adapter, EmbeddingRerankPort)
        assert adapter.profile == RetrievalProfile.BGE_M3
        assert adapter.collection_name == "compliance_bge_m3"

        docs = await adapter.embed_documents(["CBSA Memorandum D13-4-7"])
        assert len(docs) == 1
        assert isinstance(docs[0], HybridVector)
        assert len(docs[0].dense) == 1024
        assert docs[0].sparse_indices == [10, 42]

        q = await adapter.embed_query("software royalties")
        assert q.dense == dense_q

        candidates = [
            RankedCandidate(
                chunk_id="c1",
                score=0.5,
                text="general tariff note",
                payload={"doc_id": "D1"},
            ),
            RankedCandidate(
                chunk_id="c2",
                score=0.4,
                text="royalty fee valuation",
                payload={"doc_id": "D13-4-7"},
            ),
        ]
        reranked = await adapter.rerank("software royalties", candidates, top_n=2)
        assert [c.chunk_id for c in reranked] == ["c2", "c1"]
        assert reranked[0].payload == {"doc_id": "D13-4-7"}
        assert math.isclose(reranked[0].score, 0.97, rel_tol=1e-6)

        assert await adapter.healthcheck() is True

    @pytest.mark.parametrize(
        "bad_url",
        [
            "https://us.external-bge.example.com",
            "https://ca.external-bge.example.com",
            "http://remote-gpu.internal:8081",
        ],
    )
    def test_http_bge_m3_adapter_rejects_external_urls_in_enclave(self, bad_url: str) -> None:
        enclave = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)
        with pytest.raises(SovereigntyViolationError):
            HttpBgeM3Adapter(base_url=bad_url, settings=enclave)

        # Local / internal service hostnames remain permitted in enclave
        ok = HttpBgeM3Adapter(base_url="http://model-service:8081", settings=enclave)
        assert ok.collection_name == "compliance_bge_m3"

    async def test_deterministic_fake_retrieval_adapter(self) -> None:
        adapter = DeterministicFakeRetrievalAdapter()
        assert isinstance(adapter, EmbeddingRerankPort)
        assert await adapter.healthcheck() is True

        vecs = await adapter.embed_documents(
            ["AES-256 encryption export GEP-45", "CUSMA certificate"]
        )
        assert len(vecs) == 2
        for vec in vecs:
            assert len(vec.dense) == 1024
            norm = math.sqrt(sum(x * x for x in vec.dense))
            assert math.isclose(norm, 1.0, rel_tol=1e-5)
            assert len(vec.sparse_indices) > 0

        q_vec = await adapter.embed_query("AES-256 encryption export GEP-45")
        assert q_vec.dense == vecs[0].dense

        reranked = await adapter.rerank(
            "encryption GEP-45 export",
            [
                RankedCandidate(chunk_id="unrelated", score=0.9, text="invoice shipping weight"),
                RankedCandidate(
                    chunk_id="match", score=0.1, text="GEP-45 encryption export control"
                ),
            ],
            top_n=1,
        )
        assert [c.chunk_id for c in reranked] == ["match"]


class TestLlmPortsAndAdapters:
    async def test_scripted_and_deterministic_fallback_llm_adapters(self) -> None:
        scripted = ScriptedLlmAdapter(
            responses=[_SimpleStructuredSchema(summary="scripted", compliant=False, score=3)]
        )
        assert isinstance(scripted, LlmPort)
        assert await scripted.healthcheck() is True
        res = await scripted.generate_structured("sys", "user", _SimpleStructuredSchema)
        assert isinstance(res, LlmResult)
        assert res.parsed.summary == "scripted"
        assert len(scripted.calls) == 1

        fallback = DeterministicFallbackLlmAdapter()
        assert isinstance(fallback, LlmPort)
        assert await fallback.healthcheck() is True
        prompt = (
            "obligation_id: CBSA-VAL-ROYALTY\n"
            "[CBSA | D13-4-7 | D13-4-7-Sec-12 | p.4]\n"
            "Royalties and licence fees required as a condition of sale must be added to "
            "price paid or payable."
        )
        fb_res = await fallback.generate_structured(
            "You are a compliance auditor.", prompt, _SampleFindingOutput
        )
        assert fb_res.parsed.obligation_id == "CBSA-VAL-ROYALTY"
        assert fb_res.parsed.verdict == VerdictStatus.INSUFFICIENT_EVIDENCE
        assert len(fb_res.parsed.citations) >= 1
        assert fb_res.parsed.citations[0]["verbatim_quote"] in prompt
        assert len(fb_res.parsed.citations[0]["verbatim_quote"]) >= 20

    async def test_openai_compatible_vllm_adapter_and_resolver(
        self, httpx_mock: HTTPXMock
    ) -> None:
        enclave_settings = Settings(_env_file=None, sovereign_mode=SovereignMode.ENCLAVE)

        bad_settings = Settings(
            _env_file=None,
            sovereign_mode=SovereignMode.DEV_HYBRID,
            vllm_base_url="https://us.vllm.example.com/v1",
        )
        with pytest.raises(SovereigntyViolationError):
            OpenAiCompatibleVllmAdapter(bad_settings)

        httpx_mock.add_response(
            method="GET",
            url="http://localhost:8082/v1/models",
            json={"data": [{"id": "c4ai-command-r-v01"}]},
        )
        httpx_mock.add_response(
            method="POST",
            url="http://localhost:8082/v1/chat/completions",
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"summary": "verified", "compliant": true, "score": 10}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            },
        )

        resolved = await resolve_llm_port(enclave_settings)
        assert isinstance(resolved, OpenAiCompatibleVllmAdapter)
        result = await resolved.generate_structured("sys", "usr", _SimpleStructuredSchema)
        assert result.parsed.compliant is True
        assert result.usage == LlmUsage(
            prompt_tokens=50, completion_tokens=12, total_tokens=62, estimated_cost_usd=0.0
        )

        # When vLLM is unreachable in enclave -> DeterministicFallbackLlmAdapter
        httpx_mock.add_exception(httpx.ConnectError("Connection refused"))
        fallback_resolved = await resolve_llm_port(enclave_settings)
        assert isinstance(fallback_resolved, DeterministicFallbackLlmAdapter)

        # When vLLM is unreachable in dev_hybrid with cohere_api_key -> CohereChatAdapter
        hybrid_settings = Settings(
            _env_file=None,
            sovereign_mode=SovereignMode.DEV_HYBRID,
            cohere_api_key="dev-key",
        )
        httpx_mock.add_exception(httpx.ConnectError("Connection refused"))
        cohere_resolved = await resolve_llm_port(hybrid_settings)
        assert isinstance(cohere_resolved, CohereChatAdapter)


class TestModelServiceApp:
    async def test_model_service_routes_with_mock_engine(self) -> None:
        mock_engine = _MockModelEngine()
        assert isinstance(mock_engine, ModelEngineProtocol)
        app = create_app(engine=mock_engine)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://model-service"
        ) as client:
            health = await client.get("/healthz")
            assert health.status_code == 200
            assert health.json() == {
                "status": "ok",
                "models_loaded": True,
                "device": "cuda:0 (mock RTX 3060)",
                "vram_allocated_mb": 2304.0,
            }

            embed_resp = await client.post(
                "/v1/embed",
                json={"texts": ["royalty clause", "export control"], "is_query": False},
            )
            assert embed_resp.status_code == 200
            vectors = embed_resp.json()["vectors"]
            assert len(vectors) == 2
            assert len(vectors[0]["dense"]) == 1024
            assert len(vectors[0]["sparse_indices"]) > 0

            rerank_resp = await client.post(
                "/v1/rerank",
                json={
                    "query": "export control",
                    "documents": ["commercial invoice weight", "GAC export control permit"],
                    "top_n": 1,
                },
            )
            assert rerank_resp.status_code == 200
            results = rerank_resp.json()["results"]
            assert len(results) == 1
            assert results[0]["index"] == 1
            assert results[0]["score"] > 0.0

    def test_bge_m3_engine_rtx3060_vram_guardrails(self) -> None:
        engine = BgeM3ModelEngine(batch_size=16, max_length=512, use_fp16=True)
        assert engine.batch_size <= 16
        assert engine.use_fp16 is True
        assert engine.max_length == 512
        info = engine.device_info()
        assert info["models_loaded"] is False

        with pytest.raises(ValueError):
            BgeM3ModelEngine(batch_size=32)

    def test_bge_m3_engine_double_checked_locking_prevents_duplicate_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import torch
        import transformers

        tokenizer_calls = 0
        embed_model_calls = 0
        count_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def _fake_tokenizer_from_pretrained(*_args: Any, **_kwargs: Any) -> MagicMock:
            nonlocal tokenizer_calls
            time.sleep(0.03)
            with count_lock:
                tokenizer_calls += 1
            return MagicMock()

        def _fake_embed_model_from_pretrained(*_args: Any, **_kwargs: Any) -> MagicMock:
            nonlocal embed_model_calls
            with count_lock:
                embed_model_calls += 1
            model = MagicMock()
            model.to.return_value = model
            model.eval.return_value = model
            return model

        def _fake_rerank_model_from_pretrained(*_args: Any, **_kwargs: Any) -> MagicMock:
            model = MagicMock()
            model.to.return_value = model
            model.eval.return_value = model
            return model

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            _fake_tokenizer_from_pretrained,
        )
        monkeypatch.setattr(
            transformers.AutoModel,
            "from_pretrained",
            _fake_embed_model_from_pretrained,
        )
        monkeypatch.setattr(
            transformers.AutoModelForSequenceClassification,
            "from_pretrained",
            _fake_rerank_model_from_pretrained,
        )

        engine = BgeM3ModelEngine(batch_size=8, max_length=256, use_fp16=False)

        def _worker() -> None:
            barrier.wait(timeout=5.0)
            engine.load()

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(_worker) for _ in range(6)]
            for fut in futures:
                fut.result()

        assert embed_model_calls == 1
        assert tokenizer_calls == 2
        assert engine.device_info()["models_loaded"] is True
