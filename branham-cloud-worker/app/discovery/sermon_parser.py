"""HTML parser and metadata extractor for branham.org sermon catalogues."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

SERMON_CODE_RE = re.compile(r"^\s*(\d{2})-(\d{2})(\d{2})([A-Za-z0-9]*)\s*$")
GENERIC_CODE_RE = re.compile(r"\b(\d{2}-\d{4}[A-Za-z0-9]?)\b")


@dataclass(frozen=True)
class DiscoveredSermon:
    """Metadata for a sermon discovered from an official catalogue page."""

    sermon_code: str
    title: Optional[str]
    preaching_date: Optional[str]
    preaching_location: Optional[str]
    source_url: Optional[str]
    source_pdf_url: Optional[str]
    pdf_filename: Optional[str]
    language: str = "en"


def parse_preaching_date(sermon_code: str) -> Optional[str]:
    """Derive ISO-8601 date (YYYY-MM-DD) from sermon code if unambiguous.

    Sermon codes follow YY-MMDD[suffix] (e.g., 63-0120M -> 1963-01-20).
    Codes with 00 month/day (e.g., 47-1100X, 48-0000) return None so no
    date is ever fabricated.
    """
    match = SERMON_CODE_RE.match(sermon_code)
    if not match:
        return None
    yy, mm, dd, _ = match.groups()
    year = 1900 + int(yy)
    month = int(mm)
    day = int(dd)
    if month == 0 or day == 0:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _clean_text(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = " ".join(value.split()).strip()
    return cleaned if cleaned else None


def parse_catalogue_html(
    html: str,
    base_url: str = "https://branham.org/en/MessageAudio/a",
    language: str = "en",
) -> List[DiscoveredSermon]:
    """Extract unique sermon records from branham.org MessageAudio HTML."""
    soup = BeautifulSoup(html, "lxml")
    seen: Dict[str, DiscoveredSermon] = {}

    message_blocks = soup.select("div.message")
    for block in message_blocks:
        code_el = block.select_one("div.show-for-medium-up div.prodtext") or block.select_one(
            "span.show-for-small-down"
        )
        raw_code = _clean_text(code_el.get_text() if code_el else None)
        if not raw_code:
            text_match = GENERIC_CODE_RE.search(block.get_text(" ", strip=True))
            raw_code = text_match.group(1) if text_match else None
        if not raw_code:
            continue

        sermon_code = raw_code.upper()
        if sermon_code in seen:
            continue

        title_el = block.select_one("span.prodtexttitle")
        title = _clean_text(title_el.get_text() if title_el else None)

        # First prodtext2 holds location; second holds duration; third is spare.
        meta_divs = block.select("div.prodtext2")
        location = _clean_text(meta_divs[0].get_text() if meta_divs else None)

        pdf_url: Optional[str] = None
        pdf_link = block.select_one('a[title*="PDF" i], a[href$=".pdf" i]')
        if pdf_link and pdf_link.get("href"):
            href = str(pdf_link["href"]).strip()
            if href:
                pdf_url = urljoin(base_url, href)

        stream_link = block.select_one('a[href*="/messagestream/"], a[title*="Stream" i]')
        source_url: Optional[str] = base_url
        if stream_link and stream_link.get("href"):
            source_url = urljoin(base_url, str(stream_link["href"]).strip())

        pdf_filename = f"{sermon_code}.pdf" if pdf_url else None

        seen[sermon_code] = DiscoveredSermon(
            sermon_code=sermon_code,
            title=title,
            preaching_date=parse_preaching_date(sermon_code),
            preaching_location=location,
            source_url=source_url,
            source_pdf_url=pdf_url,
            pdf_filename=pdf_filename,
            language=language,
        )

    return list(seen.values())
