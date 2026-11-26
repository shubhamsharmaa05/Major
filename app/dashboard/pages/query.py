"""Page 2: Query Playground."""
from __future__ import annotations

import html
import streamlit as st

from app.dashboard.api_client import api_get, api_post, render_sidebar_status
from app.dashboard.theme import inject_theme, kpi_card


def _render_evidence_cards(evidence: list[dict]) -> None:
    if not evidence:
        st.warning("No evidence units were retrieved for this query.")
        return
    for idx, ev in enumerate(evidence, 1):
        src = ev.get("source", "unknown")
        src_cls = "badge-graph" if src == "graph" else "badge-vector"
        hop = ev.get("hop", 0)
        ents = ev.get("entities") or []
        ent_str = ", ".join(html.escape(e) for e in ents) if ents else "None linked"
        score_badge = (
            f'<span class="badge badge-ok">score {ev["score"]:.3f}</span>'
            if ev.get("score") is not None
            else ""
        )
        title = html.escape(str(ev.get("title", "")))
        text = html.escape(str(ev.get("text", "")))
        st.markdown(
            f"""
            <div class="evidence-card">
                <div style="margin-bottom:6px;">
                    <span class="badge {src_cls}">{src.upper()}</span>
                    <span class="badge badge-hop">HOP {hop}</span>
                    {score_badge}
                    <strong style="color:#e2e8f0;">#{idx} [{title} #{ev.get('sentence_id', 0)}]</strong>
                </div>
                <div style="color:#f1f5f9;font-size:0.93rem;line-height:1.5;margin-bottom:6px;">{text}</div>
                <div style="color:#94a3b8;font-size:0.78rem;">Related entities: {ent_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render() -> None:
    inject_theme()
    render_sidebar_status()

    st.title("Query Playground")
    st.caption("Test individual questions across Vector RAG (`baseline`), `graph_experimental`, and `graph_production`.")

    ok_ds, ds_resp = api_get("/dataset/questions", params={"limit": 200})
    sample_questions = ds_resp.get("questions", []) if ok_ds and ds_resp.get("available") else []

    with st.expander("Load a sample question from HotpotQA working_set.json", expanded=False):
        if sample_questions:
            labels = [f"[{q.get('type', '?')}] {q['question']}" for q in sample_questions]
            picked = st.selectbox("Select dataset question", range(len(labels)), format_func=lambda i: labels[i])
            if st.button("Use selected question"):
                st.session_state["playground_question"] = sample_questions[picked]["question"]
                st.session_state["playground_gold"] = sample_questions[picked].get("answer")
        else:
            st.info("No `working_set.json` found on backend; enter any custom question below.")

    question = st.text_area(
        "Enter Question",
        value=st.session_state.get("playground_question", ""),
        height=90,
        placeholder="e.g., Were Scott Derrickson and Ed Wood of the same nationality?",
    )

    c_mode, c_hops, c_btn = st.columns([2, 1, 1])
    with c_mode:
        mode = st.selectbox(
            "Retrieval Mode",
            ["graph_production", "graph_experimental", "baseline"],
            help="baseline = Vector RAG; graph_experimental = GraphRAG without fallback; graph_production = GraphRAG with automatic Vector RAG fallback.",
        )
    with c_hops:
        hops = st.slider("Graph Hops", min_value=1, max_value=3, value=2, disabled=(mode == "baseline"))
    with c_btn:
        st.write("")
        st.write("")
        run_clicked = st.button("Execute Query", type="primary", use_container_width=True)

    if run_clicked:
        if not question.strip():
            st.error("Please enter a non-empty question.")
            return
        with st.spinner("Running retrieval & query pipeline..."):
            ok, res = api_post("/query", {"question": question, "mode": mode, "hops": hops})
        if not ok:
            st.error(res)
            return
        st.session_state["playground_result"] = res

    res = st.session_state.get("playground_result")
    if res:
        if res.get("error"):
            st.warning(f"Backend reported non-fatal notice: `{res['error']}`")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card("Mode", res["mode"], f"Evidence source: {res['evidence_source']}", "indigo")
        with m2:
            kpi_card(
                "Total Latency",
                f"{res['total_latency_ms']:.1f} ms",
                f"Retrieval: {res['retrieval_latency_ms']:.1f} ms",
                "blue",
            )
        with m3:
            kpi_card(
                "Seed Entities",
                str(len(res.get("seed_entities", []))),
                ", ".join(res.get("seed_entities", [])) or "None linked",
                "purple",
            )
        with m4:
            fb = res.get("fallback_used", False)
            kpi_card(
                "Fallback Used",
                "Yes" if fb else "No",
                res.get("fallback_reason") or "Direct retrieval path",
                "amber" if fb else "emerald",
            )

        st.markdown('<div class="section-header">Answer</div>', unsafe_allow_html=True)
        if res.get("answer") is not None:
            st.success(res["answer"])
        else:
            st.info(
                f"No generated answer returned (`llm_mode={res.get('llm_mode', 'mock')}`). "
                "In mock mode, only retrieved evidence is returned."
            )
        if st.session_state.get("playground_gold") and res.get("question") == st.session_state.get("playground_question"):
            st.caption(f"Dataset reference gold answer: **{st.session_state['playground_gold']}**")

        st.markdown(
            f'<div class="section-header">Retrieved Evidence ({len(res.get("evidence", []))} units)</div>',
            unsafe_allow_html=True,
        )
        _render_evidence_cards(res.get("evidence", []))


render()
