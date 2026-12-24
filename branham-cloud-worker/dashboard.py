"""Single-file Streamlit dashboard for Branham Cloud Ingestion Worker.

Run locally or against production:
    pip install streamlit
    streamlit run dashboard.py
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Optional

import streamlit as st

st.set_page_config(
    page_title="Branham Worker Monitor",
    page_icon="📚",
    layout="wide",
)


def _api_request(
    base_url: str,
    path: str,
    method: str = "GET",
    api_key: str = "",
    payload: Optional[dict[str, Any]] = None,
) -> tuple[int, dict[str, Any]]:
    url = f"{base_url.rstrip('/')}{path}"
    headers = {"Accept": "application/json"}
    data: Optional[bytes] = None
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except json.JSONDecodeError:
            return err.code, {"error": raw or str(err)}
    except Exception as exc:
        return 0, {"error": str(exc)}


with st.sidebar:
    st.header("Connexion API Worker")
    env_preset = st.radio(
        "Environnement",
        ["Local (http://localhost:10000)", "Production (Render / Custom)"],
    )
    default_url = (
        "http://localhost:10000"
        if env_preset.startswith("Local")
        else os.environ.get("WORKER_API_URL", "https://")
    )
    base_url = st.text_input("URL du Worker", value=default_url).strip()
    api_key = st.text_input(
        "WORKER_API_KEY (optionnel)",
        value=os.environ.get("WORKER_API_KEY", ""),
        type="password",
    )
    auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)
    if st.button("Rafraîchir maintenant", use_container_width=True):
        st.rerun()

st.title("Branham Cloud Ingestion Worker — Suivi Vectorisation")

if not base_url or base_url == "https://":
    st.info("Renseignez l'URL du worker dans la barre latérale (ex: `http://localhost:10000` ou `https://votre-app.onrender.com`).")
    st.stop()

health_code, health_data = _api_request(base_url, "/health")
if health_code != 200:
    st.error(f"Worker inaccessible ({base_url}/health) — code {health_code}: {health_data.get('error', health_data)}")
    st.stop()

status_code, data = _api_request(base_url, "/status")
pipeline = data.get("pipeline", {})
worker = data.get("worker", {})

if status_code != 200:
    st.warning(f"API joignable mais pipeline dégradé (code {status_code}): {data.get('error', 'Erreur inconnue')}")

total_sermons = int(pipeline.get("total_sermons", 0))
counts: dict[str, int] = pipeline.get("counts", {})
completed = int(counts.get("completed", 0))
failed = int(counts.get("failed", 0))
processing = int(counts.get("processing", 0))
pending = int(counts.get("pending", 0))
discovered = int(counts.get("discovered", 0))
requires_ocr = int(counts.get("requires_ocr", 0))
permission_required = int(counts.get("permission_required", 0))

progress = (completed / total_sermons) if total_sermons > 0 else 0.0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Sermons total", total_sermons)
col2.metric("Vectorisés (completed)", completed, f"{progress * 100:.1f}%")
col3.metric("En cours / Attente", processing + pending)
col4.metric("Paragraphes indexés", int(pipeline.get("total_paragraphs", 0)))
col5.metric("Erreurs (failed)", failed)

st.subheader("Progression de la vectorisation")
st.progress(progress, text=f"{completed} / {total_sermons} sermons vectorisés ({progress * 100:.1f}%)")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Répartition par statut")
    st.bar_chart(
        {
            "discovered": discovered,
            "pending": pending,
            "processing": processing,
            "completed": completed,
            "failed": failed,
            "requires_ocr": requires_ocr,
            "permission_required": permission_required,
        }
    )

with col_b:
    st.subheader("Métriques & Dernières erreurs")
    st.write(f"**Pages traitées :** {pipeline.get('total_pages', 0)}")
    st.write(f"**Temps moyen / sermon :** {pipeline.get('avg_processing_time_ms', 0)} ms")
    if pipeline.get("last_error"):
        st.error(f"Dernière erreur pipeline : {pipeline['last_error']}")
    else:
        st.success("Aucune erreur récente enregistrée sur les sermons.")

    running_job = worker.get("running_job")
    if running_job:
        st.info(f"Tâche en cours sur le worker : `{running_job}`")
    last_job = worker.get("last_job")
    if last_job:
        st.caption(f"Dernier job : `{last_job.get('job')}` — statut `{last_job.get('status')}`")
        if last_job.get("error"):
            st.error(f"Erreur job : {last_job['error']}")
        elif last_job.get("result") is not None:
            st.json(last_job["result"])

st.divider()
st.subheader("Actions Worker (API POST)")
act1, act2, act3, act4 = st.columns(4)

with act1:
    if st.button("1. Discover", use_container_width=True):
        code, res = _api_request(base_url, "/discover", method="POST", api_key=api_key)
        st.toast(f"Discover -> {code}: {res.get('status') or res.get('error')}")

with act2:
    limit_val = st.number_input("Limite ingest", min_value=1, max_value=500, value=5, step=1)
    if st.button("2. Ingest (limit)", use_container_width=True):
        code, res = _api_request(
            base_url,
            "/ingest",
            method="POST",
            api_key=api_key,
            payload={"limit": int(limit_val)},
        )
        st.toast(f"Ingest -> {code}: {res.get('status') or res.get('error')}")

with act3:
    if st.button("3. Retry Failed", use_container_width=True):
        code, res = _api_request(base_url, "/retry-failed", method="POST", api_key=api_key)
        st.toast(f"Retry -> {code}: {res.get('status') or res.get('error')}")

with act4:
    sermon_code = st.text_input("Code sermon", placeholder="63-0120M")
    if st.button("4. Reindex", use_container_width=True) and sermon_code.strip():
        code, res = _api_request(
            base_url,
            "/reindex",
            method="POST",
            api_key=api_key,
            payload={"sermon_code": sermon_code.strip()},
        )
        st.toast(f"Reindex -> {code}: {res.get('status') or res.get('error')}")

if auto_refresh:
    time.sleep(5)
    st.rerun()
