"""End-to-end orchestrator, repository, duplicate, retry, and permission tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import fitz
import httpx
import numpy as np
import pytest

from app.config import Settings
from app.database.paragraph_repository import ParagraphRepository
from app.database.sermon_repository import SermonRepository
from app.fetcher.pdf_fetcher import PermissionDeniedError
from app.orchestrator.ingestion_manager import IngestionManager
from app.processing.embedding_engine import EmbeddingEngine


class _FakeResponse:
    def __init__(self, data: Any, count: int | None = None) -> None:
        self.data = data
        self.count = count


class _InMemoryTableQuery:
    def __init__(self, store: List[Dict[str, Any]], table_name: str) -> None:
        self._store = store
        self._table_name = table_name
        self._op = "select"
        self._payload: Any = None
        self._on_conflict: str | None = None
        self._filters: List[tuple[str, str, Any]] = []
        self._limit: int | None = None
        self._count_mode: str | None = None

    def select(self, *_args: Any, count: str | None = None) -> "_InMemoryTableQuery":
        self._op = "select"
        self._count_mode = count
        return self

    def upsert(self, payload: Any, on_conflict: str = "") -> "_InMemoryTableQuery":
        self._op = "upsert"
        self._payload = payload
        self._on_conflict = on_conflict
        return self

    def update(self, payload: Dict[str, Any]) -> "_InMemoryTableQuery":
        self._op = "update"
        self._payload = payload
        return self

    def delete(self) -> "_InMemoryTableQuery":
        self._op = "delete"
        return self

    def eq(self, col: str, val: Any) -> "_InMemoryTableQuery":
        self._filters.append(("eq", col, val))
        return self

    def in_(self, col: str, vals: List[Any]) -> "_InMemoryTableQuery":
        self._filters.append(("in", col, set(vals)))
        return self

    def order(self, col: str) -> "_InMemoryTableQuery":
        return self

    def limit(self, n: int) -> "_InMemoryTableQuery":
        self._limit = n
        return self

    def _matches(self, row: Dict[str, Any]) -> bool:
        for kind, col, val in self._filters:
            if kind == "eq" and row.get(col) != val:
                return False
            if kind == "in" and row.get(col) not in val:
                return False
        return True

    def execute(self) -> _FakeResponse:
        if self._op == "select":
            matched = [dict(r) for r in self._store if self._matches(r)]
            total = len(matched)
            if self._limit is not None:
                matched = matched[: self._limit]
            return _FakeResponse(matched, count=total if self._count_mode == "exact" else None)

        if self._op == "update":
            updated = []
            for row in self._store:
                if self._matches(row):
                    row.update(self._payload)
                    updated.append(dict(row))
            return _FakeResponse(updated)

        if self._op == "delete":
            kept = [r for r in self._store if not self._matches(r)]
            deleted_count = len(self._store) - len(kept)
            self._store[:] = kept
            return _FakeResponse([{"deleted": deleted_count}])

        if self._op == "upsert":
            items = self._payload if isinstance(self._payload, list) else [self._payload]
            conflict_cols = [c.strip() for c in (self._on_conflict or "").split(",") if c.strip()]
            out = []
            for item in items:
                existing = None
                if conflict_cols:
                    for row in self._store:
                        if all(row.get(c) == item.get(c) for c in conflict_cols):
                            existing = row
                            break
                if existing is not None:
                    existing.update(item)
                    out.append(dict(existing))
                else:
                    new_row = dict(item)
                    new_row.setdefault("id", len(self._store) + 1)
                    self._store.append(new_row)
                    out.append(dict(new_row))
            return _FakeResponse(out)

        return _FakeResponse([])


class FakeSupabaseClient:
    def __init__(self) -> None:
        self.tables: Dict[str, List[Dict[str, Any]]] = {
            "sermons": [],
            "sermon_paragraphs": [],
        }

    def table(self, name: str) -> _InMemoryTableQuery:
        return _InMemoryTableQuery(self.tables[name], name)


class _DummyEmbedModel:
    def encode(self, texts, **_kwargs):
        return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)


def _build_pdf_bytes(text_p1: str, text_p2: str) -> bytes:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), text_p1)
    p2 = doc.new_page()
    p2.insert_text((72, 72), text_p2)
    data = doc.tobytes()
    doc.close()
    return data


SAMPLE_CATALOGUE = """
<div class="message"><div class="messagebox">
  <div class="show-for-medium-up"><div class="prodtext">63-0120M</div></div>
  <span class="prodtexttitle">The Voice Of God In This Last Days</span>
  <div class="prodtext2">Phoenix AZ</div>
  <a href="https://d2w09gj4mqt5u.cloudfront.net/repo/63-0120M.pdf" title="download PDF file">PDF</a>
</div></div>
"""


@pytest.mark.asyncio
async def test_full_pipeline_discover_ingest_dedup_and_reindex(tmp_path: Path) -> None:
    db = FakeSupabaseClient()
    sermon_repo = SermonRepository(db)
    para_repo = ParagraphRepository(db)

    pdf_bytes = _build_pdf_bytes(
        "1 Good morning, friends.",
        "2 Let us turn in the Bible.",
    )
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            text=SAMPLE_CATALOGUE,
        )
        if "MessageAudio" in str(req.url)
        else httpx.Response(200, content=pdf_bytes)
    )

    # 1. With permission=False, discovery marks permission_required and ingest is blocked
    locked_settings = Settings(
        TEMP_DIR=tmp_path,
        SOURCE_PERMISSION_CONFIRMED=False,
        RATE_LIMIT_DELAY_SECONDS=0.0,
    )
    locked_mgr = IngestionManager(
        settings=locked_settings,
        sermon_repo=sermon_repo,
        paragraph_repo=para_repo,
        embedding_engine=EmbeddingEngine(locked_settings, model=_DummyEmbedModel()),
    )
    disc_summary = await locked_mgr.discover(transport=transport)
    assert disc_summary["discovered"] == 1
    assert disc_summary["permission_required"] == 1
    with pytest.raises(PermissionDeniedError):
        await locked_mgr.ingest_pending(transport=transport)

    # 2. Confirm permission and ingest
    settings = Settings(
        TEMP_DIR=tmp_path,
        SOURCE_PERMISSION_CONFIRMED=True,
        RATE_LIMIT_DELAY_SECONDS=0.0,
        MAX_RETRIES=2,
    )
    mgr = IngestionManager(
        settings=settings,
        sermon_repo=sermon_repo,
        paragraph_repo=para_repo,
        embedding_engine=EmbeddingEngine(settings, model=_DummyEmbedModel()),
    )
    metrics = await mgr.ingest_pending(limit=5, transport=transport)
    assert metrics.sermons_completed == 1
    assert metrics.total_pages_extracted == 2
    assert metrics.total_paragraphs_extracted == 2
    assert metrics.total_embeddings_generated == 2
    assert len(db.tables["sermon_paragraphs"]) == 2
    assert db.tables["sermons"][0]["ingestion_status"] == "completed"

    # 3. Running discover again does not duplicate sermons or overwrite completed status
    await mgr.discover(transport=transport)
    assert len(db.tables["sermons"]) == 1
    assert db.tables["sermons"][0]["ingestion_status"] == "completed"

    # 4. Reindex replaces paragraphs cleanly without duplicates
    await mgr.reindex_sermon("63-0120M", transport=transport)
    assert len(db.tables["sermon_paragraphs"]) == 2
    assert list(tmp_path.glob("*.pdf")) == []


@pytest.mark.asyncio
async def test_retry_failed_recovers_after_error(tmp_path: Path) -> None:
    db = FakeSupabaseClient()
    sermon_repo = SermonRepository(db)
    para_repo = ParagraphRepository(db)
    settings = Settings(
        TEMP_DIR=tmp_path,
        SOURCE_PERMISSION_CONFIRMED=True,
        RATE_LIMIT_DELAY_SECONDS=0.0,
        MAX_RETRIES=2,
    )
    mgr = IngestionManager(
        settings=settings,
        sermon_repo=sermon_repo,
        paragraph_repo=para_repo,
        embedding_engine=EmbeddingEngine(settings, model=_DummyEmbedModel()),
    )

    fail_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, text=SAMPLE_CATALOGUE)
        if "MessageAudio" in str(req.url)
        else httpx.Response(404, text="Not found")
    )
    await mgr.discover(transport=fail_transport)
    await mgr.ingest_pending(transport=fail_transport)
    assert db.tables["sermons"][0]["ingestion_status"] == "failed"
    assert db.tables["sermons"][0]["retry_count"] == 1

    # Now PDF becomes available; retry_failed should recover it
    pdf_bytes = _build_pdf_bytes("1 Recovered paragraph.", "2 Second page.")
    ok_transport = httpx.MockTransport(lambda req: httpx.Response(200, content=pdf_bytes))
    retry_metrics = await mgr.retry_failed(transport=ok_transport)
    assert retry_metrics.sermons_completed == 1
    assert db.tables["sermons"][0]["ingestion_status"] == "completed"
