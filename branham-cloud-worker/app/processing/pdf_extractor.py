"""PyMuPDF-based PDF text & paragraph extractor with OCR detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF

from app.processing.paragraph_parser import ExtractedParagraph, split_blocks_into_paragraphs

_MIN_TEXT_CHARS_FOR_NON_OCR = 20


class PdfExtractionError(RuntimeError):
    """Raised when a PDF cannot be opened or has a corrupted structure."""


@dataclass(frozen=True)
class PdfExtractionResult:
    """Result of extracting paragraphs from a sermon PDF."""

    total_pages: int
    paragraphs: List[ExtractedParagraph]
    requires_ocr: bool
    ocr_reason: Optional[str] = None


def extract_paragraphs_from_pdf(pdf_path: Path) -> PdfExtractionResult:
    """Extract independent paragraphs per page using PyMuPDF.

    Does not fabricate paragraphs when the PDF is image-only or malformed.
    """
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise PdfExtractionError(f"Unable to open PDF {pdf_path.name}: {exc}") from exc

    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise PdfExtractionError(f"PDF {pdf_path.name} contains 0 pages.")

        extracted: List[ExtractedParagraph] = []
        paragraph_counter = 0
        total_text_chars = 0
        has_images = False

        for page_index in range(total_pages):
            page = doc.load_page(page_index)
            page_number = page_index + 1

            if page.get_images(full=False):
                has_images = True

            # "blocks" returns tuples: (x0, y0, x1, y1, text, block_no, block_type)
            # block_type == 0 corresponds to text blocks.
            raw_blocks = page.get_text("blocks")
            text_blocks = [
                str(block[4])
                for block in sorted(raw_blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
                if len(block) >= 7 and block[6] == 0 and str(block[4]).strip()
            ]

            page_paragraphs = split_blocks_into_paragraphs(text_blocks)
            for para_text in page_paragraphs:
                paragraph_counter += 1
                total_text_chars += len(para_text)
                extracted.append(
                    ExtractedParagraph(
                        page_number=page_number,
                        paragraph_number=paragraph_counter,
                        paragraph_text=para_text,
                    )
                )

        if total_text_chars < _MIN_TEXT_CHARS_FOR_NON_OCR:
            reason = (
                "Scanned/image-only PDF detected (no extractable text)."
                if has_images
                else "PDF contains insufficient extractable text; OCR or manual inspection required."
            )
            return PdfExtractionResult(
                total_pages=total_pages,
                paragraphs=[],
                requires_ocr=True,
                ocr_reason=reason,
            )

        return PdfExtractionResult(
            total_pages=total_pages,
            paragraphs=extracted,
            requires_ocr=False,
            ocr_reason=None,
        )
    finally:
        doc.close()
