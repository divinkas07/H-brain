"""Tests for PDF paragraph extraction, page preservation, OCR detection, and 384-dim embeddings."""

from __future__ import annotations

from pathlib import Path

import fitz
import numpy as np
import pytest

from app.config import Settings
from app.processing.embedding_engine import EmbeddingEngine
from app.processing.paragraph_parser import clean_paragraph_text, split_blocks_into_paragraphs
from app.processing.pdf_extractor import PdfExtractionError, extract_paragraphs_from_pdf


def test_clean_and_split_paragraphs_without_merging() -> None:
    raw = [
        "1 Good\x00 morning,\xad friends.\nLet us read the Word.",
        "   \n\t  ",
        "2 Now\u00a0turn to\nMatthew chapter five.\n\n3 Blessed are the meek.",
    ]
    result = split_blocks_into_paragraphs(raw)
    assert result == [
        "1 Good morning, friends. Let us read the Word.",
        "2 Now turn to Matthew chapter five.",
        "3 Blessed are the meek.",
    ]
    assert clean_paragraph_text("  Hello   world  ") == "Hello world"


def test_extract_paragraphs_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic.pdf"
    doc = fitz.open()

    p1 = doc.new_page()
    p1.insert_text((72, 72), "1 First paragraph on page one.")
    p1.insert_text((72, 160), "2 Second paragraph on page one.")

    p2 = doc.new_page()
    p2.insert_text((72, 72), "3 Third paragraph on page two.")

    doc.save(str(pdf_path))
    doc.close()

    extraction = extract_paragraphs_from_pdf(pdf_path)
    assert not extraction.requires_ocr
    assert extraction.total_pages == 2
    assert len(extraction.paragraphs) == 3

    assert extraction.paragraphs[0].page_number == 1
    assert extraction.paragraphs[0].paragraph_number == 1
    assert extraction.paragraphs[1].page_number == 1
    assert extraction.paragraphs[1].paragraph_number == 2
    assert extraction.paragraphs[2].page_number == 2
    assert extraction.paragraphs[2].paragraph_number == 3


def test_extract_detects_ocr_required_on_blank_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    doc = fitz.open()
    doc.new_page()  # No extractable text
    doc.save(str(pdf_path))
    doc.close()

    extraction = extract_paragraphs_from_pdf(pdf_path)
    assert extraction.requires_ocr is True
    assert extraction.paragraphs == []


def test_extract_raises_on_corrupted_pdf(tmp_path: Path) -> None:
    bad_path = tmp_path / "corrupt.pdf"
    bad_path.write_bytes(b"%PDF-1.4\nnot-valid-pdf-objects")
    with pytest.raises(PdfExtractionError):
        extract_paragraphs_from_pdf(bad_path)


import json
import httpx
from app.processing.embedding_provider import EmbeddingError
from app.processing.gemini_embedding_provider import GeminiEmbeddingProvider
from app.processing.cloudflare_embedding_provider import CloudflareEmbeddingProvider
from app.processing.cloudflare_ai_service import CloudflareAIService


def test_gemini_embedding_provider_batch_query_and_retry() -> None:
    calls = {"batch": 0, "query": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(":batchEmbedContents"):
            calls["batch"] += 1
            if calls["batch"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
            body = json.loads(request.content.decode("utf-8"))
            reqs = body["requests"]
            assert all(r["outputDimensionality"] == 768 for r in reqs)
            assert all(r["taskType"] == "RETRIEVAL_DOCUMENT" for r in reqs)
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.1] * 768} for _ in reqs]},
            )
        if request.url.path.endswith(":embedContent"):
            calls["query"] += 1
            body = json.loads(request.content.decode("utf-8"))
            assert body["taskType"] == "RETRIEVAL_QUERY"
            assert body["outputDimensionality"] == 768
            return httpx.Response(200, json={"embedding": {"values": [0.2] * 768}})
        return httpx.Response(404)

    settings = Settings(
        GEMINI_API_KEY="test-key",
        GEMINI_EMBEDDING_DIMENSION=768,
        EMBEDDING_BATCH_SIZE=2,
        MAX_RETRIES=2,
    )
    provider = GeminiEmbeddingProvider(settings, transport=httpx.MockTransport(handler))
    engine = EmbeddingEngine(settings, provider=provider)

    res = engine.embed_documents(["Para one", "Para two", "Para three"], ids=["p1", "p2", "p3"])
    assert [item.id for item in res.items] == ["p1", "p2", "p3"]
    assert all(len(item.embedding) == 768 for item in res.items)
    assert res.total_input_tokens > 0
    assert res.estimated_cost_usd >= 0
    assert calls["batch"] == 3  # 1 retry + 2 batches

    q_vec = engine.embed_query("Faith is the substance")
    assert len(q_vec) == 768
    assert calls["query"] == 1


def test_gemini_embedding_provider_rejects_dimension_mismatch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [0.1] * 384}]})

    settings = Settings(GEMINI_API_KEY="test-key", GEMINI_EMBEDDING_DIMENSION=768)
    provider = GeminiEmbeddingProvider(settings, transport=httpx.MockTransport(handler))
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        provider.embed_documents(["Para one"], ids=["p1"])


def test_cloudflare_embedding_provider_batches_and_validates_gateway_response() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embeddings/batch"
        assert request.headers["Authorization"] == "Bearer gateway-secret"
        body = json.loads(request.content.decode("utf-8"))
        requests.append(body)
        return httpx.Response(200, json={"embeddings": [[0.25] * 768 for _ in body["texts"]], "input_tokens": 12})

    settings = Settings(
        CLOUDFLARE_AI_GATEWAY_URL="https://gateway.example",
        CLOUDFLARE_AI_GATEWAY_SECRET="gateway-secret",
        EMBEDDING_BATCH_SIZE=2,
    )
    provider = CloudflareEmbeddingProvider(settings, transport=httpx.MockTransport(handler))
    result = provider.embed_documents(["one", "two", "three"], ids=["p1", "p2", "p3"])
    assert [item.id for item in result.items] == ["p1", "p2", "p3"]
    assert [item.index for item in result.items] == [0, 1, 2]
    assert all(len(item.embedding) == 768 for item in result.items)
    assert result.total_input_tokens == 24
    assert [len(request["texts"]) for request in requests] == [2, 1]


def test_cloudflare_ai_service_generate_and_rerank() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/generate"):
            return httpx.Response(200, json={"answer": "Grounded answer", "citations": [], "supported": True})
        return httpx.Response(200, json={"results": [{"index": 0, "score": 0.9}]})

    service = CloudflareAIService(Settings(
        CLOUDFLARE_AI_GATEWAY_URL="https://gateway.example",
        CLOUDFLARE_AI_GATEWAY_SECRET="gateway-secret",
    ), transport=httpx.MockTransport(handler))
    generated = service.generate("Question", [{"text": "Passage"}])
    reranked = service.rerank("Question", [{"text": "Passage"}])
    assert generated["answer"] == "Grounded answer"
    assert reranked == [{"index": 0, "score": 0.9}]
    assert paths == ["/api/generate", "/api/rerank"]
