"""Paragraph cleaning and splitting without merging or altering meaning."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


@dataclass(frozen=True)
class ExtractedParagraph:
    """Single paragraph unit ready for embedding and database storage."""

    page_number: int
    paragraph_number: int
    paragraph_text: str


def clean_paragraph_text(raw_text: str) -> str:
    """Remove control/parasite characters and normalize whitespace without altering text."""
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\xad", "")  # soft hyphen
    text = _CONTROL_CHARS_RE.sub("", text)
    # Collapse internal line breaks within a single paragraph block into spaces
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    joined = " ".join(line for line in lines if line)
    return _MULTI_SPACE_RE.sub(" ", joined).strip()


def split_blocks_into_paragraphs(blocks: List[str]) -> List[str]:
    """Clean text blocks into independent non-empty paragraphs without merging."""
    paragraphs: List[str] = []
    for block in blocks:
        # Preserve explicit double-newline separations inside a single block
        sub_blocks = _MULTI_NEWLINE_RE.split(block)
        for sub in sub_blocks:
            cleaned = clean_paragraph_text(sub)
            if cleaned:
                paragraphs.append(cleaned)
    return paragraphs
