"""Tests for the HTTP health/trigger server."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from app.config import Settings
from app.server import create_http_server


class _FakeSermonRepo:
    def get_status_summary(self) -> dict[str, Any]:
        return {"counts_by_status": {"completed": 3}, "total_sermons": 3}


class _FakeManager:
    async def discover(self, catalogue_url: str | None = None) -> dict[str, Any]:
        return {"discovered": 2, "catalogue_url": catalogue_url}

    async def ingest_pending(self, limit: int | None = None) -> dict[str, Any]:
        return {"processed": limit or 0}

    async def retry_failed(self, limit: int | None = None) -> dict[str, Any]:
        return {"retried": limit or 0}

    async def reindex_sermon(self, sermon_code: str) -> dict[str, Any]:
        return {"reindexed": sermon_code}


def _request(url: str, method: str = "GET", headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_http_server_health_status_and_triggers() -> None:
    settings = Settings(WORKER_API_KEY="secret-token")
    server = create_http_server(
        host="127.0.0.1",
        port=0,
        settings=settings,
        manager_factory=lambda: (_FakeManager(), _FakeSermonRepo()),  # type: ignore[return-value]
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        code, body = _request(f"{base}/health")
        assert code == 200
        assert body["status"] == "ok"

        code, body = _request(f"{base}/status")
        assert code == 200
        assert body["pipeline"]["total_sermons"] == 3

        code, _ = _request(f"{base}/discover", method="POST")
        assert code == 401

        code, body = _request(
            f"{base}/discover",
            method="POST",
            headers={"Authorization": "Bearer secret-token"},
        )
        assert code == 202
        assert body["status"] == "started"

        # Wait briefly for background thread to complete
        for _ in range(20):
            _, status_body = _request(f"{base}/status")
            if status_body["worker"]["running_job"] is None:
                break
            time.sleep(0.05)

        assert status_body["worker"]["last_job"]["status"] == "completed"
        assert status_body["worker"]["last_job"]["result"]["discovered"] == 2
    finally:
        server.shutdown()
        server.server_close()
