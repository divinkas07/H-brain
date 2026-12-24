"""Catalogue discovery client for official VGR sermon listings."""

from __future__ import annotations

import asyncio
from typing import List, Optional

import httpx

from app.config import Settings
from app.discovery.sermon_parser import DiscoveredSermon, parse_catalogue_html
from app.discovery.source_validator import is_allowed_https_url
from app.monitoring.logger import get_logger

logger = get_logger(__name__)


class CatalogueDiscoveryEngine:
    """Fetches and parses official sermon catalogue pages with retry & rate limits."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def discover(
        self,
        catalogue_url: Optional[str] = None,
        language: str = "en",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> List[DiscoveredSermon]:
        """Fetch catalogue HTML and return deduplicated DiscoveredSermon records."""
        target_url = catalogue_url or self._settings.CATALOGUE_URL
        if not is_allowed_https_url(target_url, self._settings.ALLOWED_SOURCE_DOMAINS):
            raise ValueError(
                f"Catalogue URL {target_url!r} is not HTTPS or not in ALLOWED_SOURCE_DOMAINS."
            )

        html = await self._fetch_html_with_retry(target_url, transport=transport)
        sermons = parse_catalogue_html(html, base_url=target_url, language=language)
        logger.info(
            "Catalogue discovery completed",
            extra={"catalogue_url": target_url, "discovered_count": len(sermons)},
        )
        return sermons

    async def _fetch_html_with_retry(
        self,
        url: str,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> str:
        last_exc: Optional[Exception] = None
        headers = {"User-Agent": self._settings.USER_AGENT}
        timeout = httpx.Timeout(self._settings.REQUEST_TIMEOUT)

        async with httpx.AsyncClient(
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
        ) as client:
            for attempt in range(self._settings.MAX_RETRIES + 1):
                try:
                    response = await client.get(url)
                    response.raise_for_status()
                    return response.text
                except (httpx.HTTPError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if attempt >= self._settings.MAX_RETRIES:
                        break
                    delay = min(2**attempt, 30)
                    logger.warning(
                        "Catalogue fetch failed; retrying",
                        extra={"url": url, "attempt": attempt + 1, "delay_s": delay, "error": str(exc)},
                    )
                    await asyncio.sleep(delay)

        raise RuntimeError(f"Failed to fetch catalogue {url}: {last_exc}") from last_exc
