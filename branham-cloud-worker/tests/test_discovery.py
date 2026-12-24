"""Tests for source discovery, metadata extraction, and domain/permission validation."""

from __future__ import annotations

import httpx
import pytest

from app.config import Settings
from app.discovery.catalogue import CatalogueDiscoveryEngine
from app.discovery.sermon_parser import parse_catalogue_html, parse_preaching_date
from app.discovery.source_validator import validate_source_for_ingestion

SAMPLE_HTML = """
<html><body>
<div class="large-24 medium-24 small-24 columns end message">
  <div class="messagebox">
    <div class="large-5 show-for-medium-up columns"><div class="prodtext"> 63-0120M</div></div>
    <div class="large-15 columns">
      <div class="prodtext"><span class="prodtexttitle">The Voice Of God In This Last Days</span></div>
      <div class="small-24 columns">
        <div class="prodtext2"> Phoenix AZ</div>
        <div class="prodtext2"> 90 min</div>
      </div>
    </div>
    <div class="large-4 columns">
      <a target="_blank" href="https://d2w09gj4mqt5u.cloudfront.net/repo/abc/test63.pdf" title="download PDF file">PDF</a>
      <a href="/en/messagestream/ENG=63-0120M" title="Stream Audio">Stream</a>
    </div>
  </div>
</div>
<div class="large-24 medium-24 small-24 columns end message">
  <div class="messagebox">
    <div class="large-5 show-for-medium-up columns"><div class="prodtext"> 63-0120M</div></div>
    <div class="prodtext"><span class="prodtexttitle">Duplicate Entry</span></div>
  </div>
</div>
<div class="large-24 medium-24 small-24 columns end message">
  <div class="messagebox">
    <div class="large-5 show-for-medium-up columns"><div class="prodtext"> 48-0000</div></div>
    <div class="prodtext"><span class="prodtexttitle">Unknown Date And Location</span></div>
    <div class="prodtext2"> </div>
  </div>
</div>
</body></html>
"""


def test_parse_preaching_date_valid_and_unknown() -> None:
    assert parse_preaching_date("63-0120M") == "1963-01-20"
    assert parse_preaching_date("47-0412") == "1947-04-12"
    # 00 month or 00 day must stay None (never invented)
    assert parse_preaching_date("47-1100X") is None
    assert parse_preaching_date("48-0000") is None


def test_parse_catalogue_html_deduplicates_and_preserves_nulls() -> None:
    sermons = parse_catalogue_html(SAMPLE_HTML, base_url="https://branham.org/en/MessageAudio/a")
    assert len(sermons) == 2

    first = sermons[0]
    assert first.sermon_code == "63-0120M"
    assert first.title == "The Voice Of God In This Last Days"
    assert first.preaching_date == "1963-01-20"
    assert first.preaching_location == "Phoenix AZ"
    assert first.source_pdf_url == "https://d2w09gj4mqt5u.cloudfront.net/repo/abc/test63.pdf"
    assert first.pdf_filename == "63-0120M.pdf"
    assert first.source_url == "https://branham.org/en/messagestream/ENG=63-0120M"
    assert first.language == "en"

    second = sermons[1]
    assert second.sermon_code == "48-0000"
    assert second.preaching_date is None
    assert second.preaching_location is None
    assert second.source_pdf_url is None  # Never fabricated


def test_validate_source_blocks_unconfirmed_and_disallowed_domains() -> None:
    blocked = validate_source_for_ingestion(
        source_pdf_url="https://d2w09gj4mqt5u.cloudfront.net/repo/a.pdf",
        allowed_pdf_domains=["d2w09gj4mqt5u.cloudfront.net"],
        permission_confirmed=False,
    )
    assert not blocked.allowed
    assert blocked.status == "permission_required"

    wrong_domain = validate_source_for_ingestion(
        source_pdf_url="https://evil.example.com/a.pdf",
        allowed_pdf_domains=["d2w09gj4mqt5u.cloudfront.net"],
        permission_confirmed=True,
    )
    assert not wrong_domain.allowed
    assert wrong_domain.status == "permission_required"

    allowed = validate_source_for_ingestion(
        source_pdf_url="https://d2w09gj4mqt5u.cloudfront.net/repo/a.pdf",
        allowed_pdf_domains=["d2w09gj4mqt5u.cloudfront.net"],
        permission_confirmed=True,
    )
    assert allowed.allowed
    assert allowed.status == "pending"


@pytest.mark.asyncio
async def test_catalogue_discovery_engine_fetches_and_parses() -> None:
    settings = Settings(RATE_LIMIT_DELAY_SECONDS=0.0)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=SAMPLE_HTML)
    )
    engine = CatalogueDiscoveryEngine(settings)
    sermons = await engine.discover(transport=transport)
    assert len(sermons) == 2
    assert sermons[0].sermon_code == "63-0120M"
