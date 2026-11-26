"""HTTP client connecting the Streamlit dashboard to the FastAPI backend."""
from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

def _resolve_default_api_url() -> str:
    env_url = os.environ.get("GRAPHRAG_API_URL")
    if env_url:
        return env_url.rstrip("/")
    try:
        secret_url = st.secrets.get("GRAPHRAG_API_URL")
        if secret_url:
            return str(secret_url).rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:8000"


def get_api_url() -> str:
    return st.session_state.get("api_url", _resolve_default_api_url()).rstrip("/")


def api_get(path: str, params: dict[str, Any] | None = None, timeout: float = 15.0) -> tuple[bool, Any]:
    url = f"{get_api_url()}{path}"
    try:
        r = requests.get(url, params=params, timeout=timeout)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            return False, f"HTTP {r.status_code}: {detail}"
        return True, r.json()
    except requests.RequestException as exc:
        return False, f"Backend unreachable at {url} ({type(exc).__name__}). Start FastAPI with `uvicorn app.main:app --port 8000`."


def api_post(path: str, payload: dict[str, Any], timeout: float = 45.0) -> tuple[bool, Any]:
    url = f"{get_api_url()}{path}"
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            return False, f"HTTP {r.status_code}: {detail}"
        return True, r.json()
    except requests.RequestException as exc:
        return False, f"Backend unreachable at {url} ({type(exc).__name__}). Start FastAPI with `uvicorn app.main:app --port 8000`."


def render_sidebar_status() -> dict[str, Any] | None:
    """Render shared sidebar API configuration and live health badge."""
    with st.sidebar:
        st.markdown("### Platform Connection")
        api_url = st.text_input(
            "FastAPI Backend URL",
            value=get_api_url(),
            key="api_url_input",
            help="URL of the running FastAPI backend server.",
        )
        st.session_state["api_url"] = api_url.strip() or _resolve_default_api_url()

        ok, health = api_get("/health", timeout=4.0)
        if ok:
            status = health.get("status", "unknown")
            idx_ok = health.get("graph_index_available", False)
            llm_mode = health.get("llm_mode", "unknown")
            emb_kind = health.get("embedder_kind") or "unavailable"
            badge = "ONLINE" if status == "ok" else "DEGRADED"
            color = "#10b981" if status == "ok" else "#f59e0b"
            st.markdown(
                f"""
                <div style="padding:10px 12px;border-radius:10px;background:#111827;border:1px solid #1e293b;margin-top:6px;">
                    <div style="font-size:0.75rem;color:#94a3b8;">BACKEND STATUS</div>
                    <div style="font-weight:700;color:{color};font-size:0.95rem;">● {badge} (v{health.get('version', '?')})</div>
                    <div style="font-size:0.78rem;color:#cbd5e1;margin-top:4px;">
                        Index: <b>{'Ready' if idx_ok else 'Missing'}</b> · Embedder: <b>{emb_kind}</b><br/>
                        LLM Mode: <b>{llm_mode}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return health
        st.error(health)
        return None
