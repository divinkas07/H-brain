"""Tests for Settings environment variable parsing."""

from __future__ import annotations

import pytest

from app.config import Settings


def test_allowed_domains_accept_csv_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_SOURCE_DOMAINS", "branham.org, custom.org")
    monkeypatch.setenv("ALLOWED_PDF_DOMAINS", "cdn.example.com,branham.org")
    settings = Settings()
    assert settings.ALLOWED_SOURCE_DOMAINS == ["branham.org", "custom.org"]
    assert settings.ALLOWED_PDF_DOMAINS == ["cdn.example.com", "branham.org"]


def test_allowed_domains_accept_empty_env_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_SOURCE_DOMAINS", "")
    monkeypatch.setenv("ALLOWED_PDF_DOMAINS", "   ")
    settings = Settings()
    assert settings.ALLOWED_SOURCE_DOMAINS == ["branham.org", "legacy.branham.org"]
    assert settings.ALLOWED_PDF_DOMAINS == [
        "d2w09gj4mqt5u.cloudfront.net",
        "branham.org",
        "legacy.branham.org",
    ]


def test_allowed_domains_accept_json_array_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_SOURCE_DOMAINS", '["Branham.org", "legacy.branham.org"]')
    settings = Settings()
    assert settings.ALLOWED_SOURCE_DOMAINS == ["branham.org", "legacy.branham.org"]
