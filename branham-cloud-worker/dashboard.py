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
import urllib.parse
import urllib.request
from typing import Any, Optional

import streamlit as st

st.set_page_config(
    page_title="Branham Worker Monitor (Gemini 768d)",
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
        with urllib.request.urlopen(req, timeout=20) as resp:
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

st.title("Branham Cloud Ingestion Worker — Suivi & Contrôle (Gemini 768d)")

if not base_url or base_url == "https://":
    st.info(
        "Renseignez l'URL du worker dans la barre latérale (ex: `http://localhost:10000` ou `https://votre-app.onrender.com`)."
    )
    st.stop()

health_code, health_data = _api_request(base_url, "/health")
if health_code != 200:
    st.error(f"Worker inaccessible ({base_url}/health) — code {health_code}: {health_data.get('error', health_data)}")
    st.stop()

status_code, data = _api_request(base_url, "/status")
pipeline = data.get("pipeline", {})
worker = data.get("worker", {})
cfg = data.get("config", {})

if status_code != 200:
    st.warning(f"API joignable mais pipeline dégradé (code {status_code}): {data.get('error', 'Erreur inconnue')}")

# --- Checkpoints de configuration (v2 Gemini) ---
with st.expander("Checkpoints Configuration Worker (Gemini & Sécurité)", expanded=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Provider", str(cfg.get("embedding_provider", "?")))
    c2.metric("Modèle", str(cfg.get("embedding_model", "?")))
    c3.metric("Dimensions", str(cfg.get("embedding_dimension", "?")))
    c4.metric(
        "GEMINI_API_KEY",
        "OK" if cfg.get("gemini_api_key_configured") else "MANQUANTE",
    )
    c5.metric(
        "Droits Source",
        "CONFIRMÉ" if cfg.get("source_permission_confirmed") else "BLOQUÉ (false)",
    )
    if cfg and not cfg.get("gemini_api_key_configured"):
        st.error("`GEMINI_API_KEY` n'est pas configurée sur le worker : l'ingestion échouera.")
    if cfg and not cfg.get("source_permission_confirmed"):
        st.warning("`SOURCE_PERMISSION_CONFIRMED=false` : l'ingestion est bloquée en `permission_required`.")

# --- Métriques globales ---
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

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Sermons total", total_sermons)
m2.metric("Vectorisés (completed)", completed, f"{progress * 100:.1f}%")
m3.metric("En cours / Attente", processing + pending)
m4.metric("Paragraphes indexés", int(pipeline.get("total_paragraphs", 0)))
m5.metric("Erreurs (failed)", failed)

st.subheader("Progression de la vectorisation")
st.progress(progress, text=f"{completed} / {total_sermons} sermons vectorisés ({progress * 100:.1f}%)")

tab_overview, tab_sermons, tab_search = st.tabs(
    ["Vue globale & Actions", "Checkpoints & Erreurs par sermon", "Test Recherche RAG (Gemini 768d)"]
)

with tab_overview:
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
        st.subheader("Télémétrie, Tokens & Dernier Job")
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
            st.caption(
                f"Dernier job : `{last_job.get('job')}` — statut `{last_job.get('status')}` "
                f"({last_job.get('finished_at', '')})"
            )
            if last_job.get("error"):
                st.error(f"Erreur job : {last_job['error']}")
            elif isinstance(last_job.get("result"), dict):
                res = last_job["result"]
                if "total_input_tokens" in res or "estimated_cost_usd" in res:
                    t1, t2, t3 = st.columns(3)
                    t1.metric("Tokens Gemini (job)", int(res.get("total_input_tokens", 0)))
                    t2.metric("Coût estimé ($)", f"${float(res.get('estimated_cost_usd', 0.0)):.6f}")
                    t3.metric("Embeddings (job)", int(res.get("total_embeddings_generated", 0)))
                st.json(res)

    st.divider()
    st.subheader("Points de contrôle & Actions Worker")
    act1, act2, act3, act4, act5 = st.columns(5)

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
        if st.button("3. Ingest ALL", use_container_width=True):
            code, res = _api_request(
                base_url,
                "/ingest",
                method="POST",
                api_key=api_key,
                payload={"all": True},
            )
            st.toast(f"Ingest ALL -> {code}: {res.get('status') or res.get('error')}")

    with act4:
        if st.button("4. Retry Failed", use_container_width=True):
            code, res = _api_request(base_url, "/retry-failed", method="POST", api_key=api_key)
            st.toast(f"Retry -> {code}: {res.get('status') or res.get('error')}")

    with act5:
        sermon_code = st.text_input("Code sermon", placeholder="63-0120M")
        if st.button("5. Reindex", use_container_width=True) and sermon_code.strip():
            code, res = _api_request(
                base_url,
                "/reindex",
                method="POST",
                api_key=api_key,
                payload={"sermon_code": sermon_code.strip()},
            )
            st.toast(f"Reindex -> {code}: {res.get('status') or res.get('error')}")

with tab_sermons:
    st.subheader("Suivi détaillé des sermons (Checkpoints & Erreurs)")
    f1, f2 = st.columns([2, 1])
    status_opt = f1.selectbox(
        "Filtrer par statut",
        ["tous", "failed", "processing", "completed", "pending", "requires_ocr", "permission_required", "discovered"],
    )
    row_limit = f2.number_input("Nombre max", min_value=5, max_value=100, value=25, step=5)
    query_str = f"?limit={int(row_limit)}"
    if status_opt != "tous":
        query_str += f"&status={urllib.parse.quote(status_filter := status_opt)}"
    s_code, s_data = _api_request(base_url, f"/sermons{query_str}")
    if s_code == 200:
        rows = s_data.get("sermons", [])
        if rows:
            st.dataframe(rows, use_container_width=True)
        else:
            st.info("Aucun sermon trouvé pour ce filtre.")
    else:
        st.warning(f"Endpoint `/sermons` indisponible (code {s_code}) : {s_data.get('error', s_data)}")

with tab_search:
    st.subheader("Tester la recherche sémantique (Gemini `gemini-embedding-001` 768d)")
    q_text = st.text_input("Requête", placeholder="Faith is the substance of things hoped for")
    q_col1, q_col2 = st.columns(2)
    q_limit = q_col1.slider("Nombre de résultats", min_value=1, max_value=20, value=5)
    q_thresh = q_col2.slider("Seuil de similarité", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
    if st.button("Rechercher", type="primary") and q_text.strip():
        r_code, r_data = _api_request(
            base_url,
            "/search",
            method="POST",
            api_key=api_key,
            payload={"query": q_text.strip(), "limit": q_limit, "threshold": q_thresh},
        )
        if r_code == 200:
            st.caption(
                f"Modèle : `{r_data.get('model')}` | Dimensions : `{r_data.get('dimension')}` | Résultats : `{r_data.get('count')}`"
            )
            for match in r_data.get("matches", []):
                with st.container(border=True):
                    st.markdown(
                        f"**{match.get('sermon_code')} — {match.get('title')}** "
                        f"(Page {match.get('page_number')}, §{match.get('paragraph_number')}) "
                        f"— Similarité : `{float(match.get('similarity', 0)):.3f}`"
                    )
                    st.write(match.get("paragraph_text", ""))
        else:
            st.error(f"Erreur recherche ({r_code}) : {r_data.get('error', r_data)}")

if auto_refresh:
    time.sleep(5)
    st.rerun()
