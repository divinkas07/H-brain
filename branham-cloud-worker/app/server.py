"""Lightweight HTTP server for Render/cloud Web Service health checks & triggers."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

from app.config import Settings
from app.database.sermon_repository import SermonRepository
from app.orchestrator.ingestion_manager import IngestionManager
from app.processing.embedding_engine import EmbeddingEngine

logger = logging.getLogger(__name__)

ManagerFactory = Callable[[], tuple[IngestionManager, SermonRepository]]


class WorkerServerState:
    """Thread-safe state tracking the active or last background ingestion job."""

    def __init__(self, settings: Settings, manager_factory: ManagerFactory) -> None:
        self.settings = settings
        self.manager_factory = manager_factory
        self._lock = threading.Lock()
        self.running_job: Optional[str] = None
        self.last_job: Optional[dict[str, Any]] = None
        self._jobs: dict[str, dict[str, Any]] = {}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running_job": self.running_job,
                "last_job": self.last_job,
                "jobs": self._jobs,
            }

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)

    def start_job(self, job_name: str, runner: Callable[[IngestionManager], Any], *, job_id: Optional[str] = None) -> bool:
        """Start a background job if none is currently running."""
        with self._lock:
            if job_id and job_id in self._jobs:
                return False
            if self.running_job is not None:
                return False
            self.running_job = job_name
            if job_id:
                self._jobs[job_id] = {"job_id": job_id, "status": "processing", "job": job_name}
                if len(self._jobs) > 100:
                    oldest = next(iter(self._jobs))
                    if oldest != job_id:
                        self._jobs.pop(oldest, None)

        def _worker() -> None:
            started_at = datetime.now(timezone.utc).isoformat()
            result_payload: dict[str, Any] = {
                "job": job_name,
                "started_at": started_at,
            }
            if job_id:
                result_payload["job_id"] = job_id
            try:
                manager, _ = self.manager_factory()
                output = runner(manager)
                if hasattr(output, "to_dict"):
                    output = output.to_dict()
                result_payload["status"] = "completed"
                result_payload["result"] = output
            except Exception as exc:
                logger.exception("Background job %s failed: %s", job_name, exc)
                result_payload["status"] = "failed"
                result_payload["error"] = str(exc)
            finally:
                result_payload["finished_at"] = datetime.now(timezone.utc).isoformat()
                with self._lock:
                    self.last_job = result_payload
                    self.running_job = None
                    if job_id:
                        self._jobs[job_id] = result_payload

        thread = threading.Thread(target=_worker, name=f"worker-{job_name}", daemon=True)
        thread.start()
        return True


def _make_handler(state: WorkerServerState) -> type[BaseHTTPRequestHandler]:
    class WorkerRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("http %s - %s", self.address_string(), format % args)

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _is_authorized(self, *, require_configured: bool = False) -> bool:
            api_key = state.settings.WORKER_API_KEY.strip()
            if not api_key:
                return not require_configured
            auth_header = self.headers.get("Authorization", "")
            x_api_key = self.headers.get("X-API-Key", "")
            if x_api_key == api_key:
                return True
            if auth_header.startswith("Bearer ") and auth_header[7:].strip() == api_key:
                return True
            return False

        def _read_json_body(self) -> dict[str, Any]:
            content_length = int(self.headers.get("Content-Length", "0") or "0")
            if content_length <= 0:
                return {}
            raw = self.rfile.read(content_length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/health", "/ping"):
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return

            if parsed.path in ("/", "/status"):
                job_info = state.snapshot()
                config_info = {
                    "embedding_provider": state.settings.EMBEDDING_PROVIDER,
                    "embedding_model": state.settings.active_embedding_model,
                    "embedding_dimension": state.settings.active_embedding_dimension,
                    "embedding_batch_size": state.settings.EMBEDDING_BATCH_SIZE,
                    "gemini_api_key_configured": bool(state.settings.GEMINI_API_KEY.strip()),
                    "cloudflare_gateway_configured": bool(
                        state.settings.CLOUDFLARE_AI_GATEWAY_URL.strip()
                        and state.settings.CLOUDFLARE_AI_GATEWAY_SECRET.strip()
                    ),
                    "source_permission_confirmed": state.settings.SOURCE_PERMISSION_CONFIRMED,
                    "worker_concurrency": state.settings.WORKER_CONCURRENCY,
                    "max_retries": state.settings.MAX_RETRIES,
                }
                try:
                    _, sermon_repo = state.manager_factory()
                    summary = sermon_repo.get_status_summary()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "pipeline": summary,
                            "worker": job_info,
                            "config": config_info,
                        },
                    )
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {
                            "status": "degraded",
                            "error": str(exc),
                            "worker": job_info,
                            "config": config_info,
                        },
                    )
                return

            if parsed.path.startswith("/ingestion/jobs/"):
                if not state.settings.WORKER_API_KEY.strip():
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "WORKER_API_KEY must be configured for queue status."})
                    return
                if not self._is_authorized(require_configured=True):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                    return
                job_id = parsed.path.rsplit("/", 1)[-1]
                job = state.get_job(job_id)
                self._send_json(HTTPStatus.OK if job else HTTPStatus.NOT_FOUND, job or {"error": "job not found"})
                return

            if parsed.path == "/sermons":
                query = parse_qs(parsed.query)
                status_filter = query.get("status", [None])[0]
                limit = int(query.get("limit", [25])[0])
                try:
                    _, sermon_repo = state.manager_factory()
                    rows = sermon_repo.list_recent(status=status_filter, limit=limit)
                    self._send_json(HTTPStatus.OK, {"sermons": rows, "count": len(rows)})
                except Exception as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/ingestion/jobs" and not state.settings.WORKER_API_KEY.strip():
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "WORKER_API_KEY must be configured for queue callbacks."})
                return
            if not self._is_authorized(require_configured=parsed.path == "/ingestion/jobs"):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                return

            query = parse_qs(parsed.query)
            body = self._read_json_body()

            if parsed.path == "/ingestion/jobs":
                job_id = str(body.get("job_id") or "").strip()
                sermon_code = str(body.get("sermon_code") or "").strip().upper()
                sermon_id = body.get("sermon_id")
                paragraph_ids = body.get("paragraph_ids")
                if not job_id or len(job_id) > 128 or not sermon_code or len(sermon_code) > 32 or not isinstance(sermon_id, int) or not isinstance(paragraph_ids, list) or len(paragraph_ids) > 1000:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "job_id, sermon_id, sermon_code and paragraph_ids are required."})
                    return
                existing = state.get_job(job_id)
                if existing:
                    self._send_json(HTTPStatus.OK, existing)
                    return
                started = state.start_job(
                    f"queue-reindex:{sermon_code}",
                    lambda manager: asyncio.run(manager.reindex_sermon(sermon_code=sermon_code)),
                    job_id=job_id,
                )
                if not started:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Worker is busy; retry this idempotent job."})
                    return
                self._send_json(HTTPStatus.ACCEPTED, {"job_id": job_id, "processing_status": "processing"})
                return

            if parsed.path == "/embed":
                texts = body.get("texts")
                if not isinstance(texts, list) or not texts:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "texts (non-empty list) is required."})
                    return
                task_type = str(body.get("task_type") or "RETRIEVAL_DOCUMENT")
                try:
                    embedder = EmbeddingEngine(state.settings)
                    res = embedder.provider.embed_batch([str(t) for t in texts], task_type=task_type)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "model": embedder.provider.model_name,
                            "dimension": embedder.provider.dimension,
                            "embeddings": [item.embedding for item in res.items],
                        },
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if parsed.path == "/search":
                query_text = str(body.get("query") or query.get("q", [""])[0]).strip()
                if not query_text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "query is required."})
                    return
                match_count = int(body.get("limit") or query.get("limit", [5])[0])
                match_threshold = float(body.get("threshold") or query.get("threshold", [0.5])[0])
                try:
                    manager, _ = state.manager_factory()
                    embedder = EmbeddingEngine(state.settings)
                    query_vec = embedder.embed_query(query_text)
                    matches = manager._paragraph_repo.search_similar(
                        query_vec,
                        match_threshold=match_threshold,
                        match_count=match_count,
                        filter_language=body.get("language"),
                        filter_sermon_code=body.get("sermon_code"),
                        embedding_model=state.settings.active_embedding_model,
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "query": query_text,
                            "model": state.settings.active_embedding_model,
                            "dimension": state.settings.active_embedding_dimension,
                            "count": len(matches),
                            "matches": matches,
                        },
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if parsed.path == "/discover":
                catalogue_url = body.get("catalogue_url") or (query.get("catalogue_url", [None])[0])
                started = state.start_job(
                    "discover",
                    lambda m: asyncio.run(m.discover(catalogue_url=catalogue_url)),
                )
            elif parsed.path == "/ingest":
                limit_raw = body.get("limit") if "limit" in body else query.get("limit", [None])[0]
                ingest_all = bool(body.get("all")) or (
                    query.get("all", ["false"])[0].lower() in ("1", "true", "yes")
                )
                limit = int(limit_raw) if limit_raw is not None else None
                if not ingest_all and limit is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Specify either limit or all=true."},
                    )
                    return
                effective_limit = None if ingest_all else limit
                started = state.start_job(
                    "ingest",
                    lambda m: asyncio.run(m.ingest_pending(limit=effective_limit)),
                )
            elif parsed.path == "/retry-failed":
                limit_raw = body.get("limit") if "limit" in body else query.get("limit", [None])[0]
                limit = int(limit_raw) if limit_raw is not None else None
                started = state.start_job(
                    "retry-failed",
                    lambda m: asyncio.run(m.retry_failed(limit=limit)),
                )
            elif parsed.path == "/reindex":
                sermon_code = body.get("sermon_code") or (query.get("sermon_code", [None])[0])
                if not sermon_code:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "sermon_code is required."},
                    )
                    return
                started = state.start_job(
                    f"reindex:{sermon_code}",
                    lambda m: asyncio.run(m.reindex_sermon(sermon_code=str(sermon_code))),
                )
            elif parsed.path == "/reindex-completed":
                limit_raw = body.get("limit") if "limit" in body else query.get("limit", [None])[0]
                limit = int(limit_raw) if limit_raw is not None else None
                started = state.start_job(
                    "reindex-completed",
                    lambda manager: asyncio.run(manager.reindex_completed(limit=limit)),
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            if not started:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error": "Another job is already running.", "worker": state.snapshot()},
                )
                return

            self._send_json(
                HTTPStatus.ACCEPTED,
                {"status": "started", "worker": state.snapshot()},
            )

    return WorkerRequestHandler


def create_http_server(
    host: str,
    port: int,
    settings: Settings,
    manager_factory: ManagerFactory,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    state = WorkerServerState(settings=settings, manager_factory=manager_factory)
    return ThreadingHTTPServer((host, port), _make_handler(state))
