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


class _FakeSentenceModel:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts, batch_size=50, normalize_embeddings=True, show_progress_bar=False):
        self.calls += 1
        return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)


def test_embedding_engine_generates_384_dim_vectors() -> None:
    settings = Settings(EMBEDDING_DIMENSION=384, BATCH_SIZE=2)
    fake_model = _FakeSentenceModel()
    engine = EmbeddingEngine(settings, model=fake_model)

    vectors = engine.encode_batch(["Para one", "Para two", "Para three"])
    assert len(vectors) == 3
    assert all(len(v) == 384 for v in vectors)
    assert fake_model.calls == 1
