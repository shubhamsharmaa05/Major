"""Page 3: Side-by-Side RAG Comparison (Baseline vs Graph Experimental vs Graph Production)."""
from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import streamlit as st

from app.dashboard.api_client import api_get, api_post, render_sidebar_status
from app.dashboard.theme import inject_theme, plotly_dark_layout


def _render_mode_column(col, mode: str, res: dict, eval_row: dict | None = None) -> None:
    with col:
        accent = "#3b82f6" if mode == "baseline" else ("#8b5cf6" if mode == "graph_experimental" else "#10b981")
        st.markdown(
            f'<div style="border-top:3px solid {accent};padding-top:10px;">'
            f'<h3 style="margin:0 0 8px 0;">{mode}</h3></div>',
            unsafe_allow_html=True,
        )
        st.metric("Retrieval Latency", f"{res['retrieval_latency_ms']:.1f} ms", f"Total: {res['total_latency_ms']:.1f} ms")
        st.write(
            f"**Evidence Source:** `{res['evidence_source']}`  \n"
            f"**Evidence Units:** {len(res.get('evidence', []))}  \n"
            f"**Fallback Used:** `{res['fallback_used']}`"
            + (f" ({res['fallback_reason']})" if res.get("fallback_reason") else "")
        )

        if mode != "baseline":
            seeds = res.get("seed_entities") or []
            hops_list = res.get("hop_numbers") or []
            st.write(f"**Seed Entities:** {', '.join(seeds) if seeds else 'None'}")
            st.write(f"**Hop Numbers:** {hops_list if hops_list else 'None'}")
            paths = res.get("graph_paths") or []
            if paths:
                with st.expander(f"Graph Paths ({len(paths)} edges)", expanded=False):
                    for p in paths:
                        st.markdown(
                            f"- `{p['source']}` ↔ `{p['target']}` *(hop {p['hop']}, [{p['title']} #{p['sentence_id']}])*"
                        )
            else:
                st.caption("Graph paths: none traversed")

        st.markdown("**Answer**")
        if res.get("answer") is not None:
            st.success(res["answer"])
        else:
            st.info(f"Not generated (`llm_mode={res.get('llm_mode', 'mock')}` — retrieval only)")

        if eval_row:
            st.markdown("**Offline Benchmark Metrics (if recorded)**")
            st.write(
                f"Correct: `{bool(eval_row.get('correct'))}` · F1: `{eval_row.get('f1', 0):.3f}` · "
                f"Faithfulness: `{eval_row.get('faith', 0):.3f}` · SFR_sent: `{eval_row.get('sfr_sent', 0):.3f}`"
            )

        context_text = " ".join(e["text"] for e in res.get("evidence", []))
        with st.expander("Retrieved Context (Budget-Fitted)", expanded=False):
            st.write(context_text or "(empty)")

        st.markdown("**Evidence Units**")
        if not res.get("evidence"):
            st.warning("No evidence units returned.")
        for e in res.get("evidence", []):
            title = html.escape(str(e["title"]))
            text = html.escape(str(e["text"]))
            st.markdown(
                f"<div class='evidence-card'>"
                f"<span class='badge {'badge-graph' if e['source']=='graph' else 'badge-vector'}'>{e['source'].upper()}</span>"
                f"<span class='badge badge-hop'>hop {e['hop']}</span> "
                f"<b>[{title} #{e['sentence_id']}]</b><br/>"
                f"<span style='font-size:0.88rem;color:#e2e8f0;'>{text}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render() -> None:
    inject_theme()
    render_sidebar_status()

    st.title("RAG Comparison")
    st.caption("Run the same question across Vector RAG (`baseline`), `graph_experimental`, and `graph_production`.")

    ok_ds, ds_resp = api_get("/dataset/questions", params={"limit": 200})
    sample_questions = ds_resp.get("questions", []) if ok_ds and ds_resp.get("available") else []

    ok_eval, eval_resp = api_get("/evaluation/summary")
    per_q_rows = (eval_resp.get("per_question") or []) if ok_eval else []

    selected_qid = None
    gold_answer = None
    if sample_questions:
        idx = st.selectbox(
            "Pick a HotpotQA question (or type your own below)",
            [-1] + list(range(len(sample_questions))),
            format_func=lambda i: "— Custom question —" if i == -1 else f"[{sample_questions[i].get('type')}] {sample_questions[i]['question']}",
        )
        if idx >= 0:
            selected_qid = sample_questions[idx]["id"]
            gold_answer = sample_questions[idx].get("answer")
            default_q = sample_questions[idx]["question"]
        else:
            default_q = st.session_state.get("cmp_question", "")
    else:
        default_q = st.session_state.get("cmp_question", "")

    q_input = st.text_input(
        "Question to compare",
        value=default_q,
        placeholder="Enter a multi-hop or comparison question...",
    )
    hops = st.slider("GraphRAG Hops", min_value=1, max_value=3, value=2)

    if st.button("Compare All Three Modes", type="primary"):
        if not q_input.strip():
            st.error("Please enter a valid non-empty question.")
            return
        st.session_state["cmp_question"] = q_input
        results = {}
        errors = []
        with st.spinner("Running baseline, graph_experimental, and graph_production..."):
            for mode in ("baseline", "graph_experimental", "graph_production"):
                ok, res = api_post("/query", {"question": q_input, "mode": mode, "hops": hops})
                if ok:
                    results[mode] = res
                else:
                    errors.append(f"{mode}: {res}")
        if errors:
            for err in errors:
                st.error(err)
        if results:
            st.session_state["cmp_results"] = results
            st.session_state["cmp_qid"] = selected_qid
            st.session_state["cmp_gold"] = gold_answer

    results = st.session_state.get("cmp_results")
    if results:
        if st.session_state.get("cmp_gold"):
            st.caption(f"Gold answer (from working_set.json): **{st.session_state['cmp_gold']}**")

        summary_rows = [
            {
                "Mode": m,
                "Retrieval Latency (ms)": r["retrieval_latency_ms"],
                "Total Latency (ms)": r["total_latency_ms"],
                "Evidence Units": len(r.get("evidence", [])),
                "Graph Units": r.get("n_graph_units", 0),
                "Fallback Used": r.get("fallback_used", False),
            }
            for m, r in results.items()
        ]
        df_cmp = pd.DataFrame(summary_rows)
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            fig1 = px.bar(
                df_cmp,
                x="Mode",
                y="Retrieval Latency (ms)",
                color="Mode",
                color_discrete_map={"baseline": "#3b82f6", "graph_experimental": "#8b5cf6", "graph_production": "#10b981"},
            )
            fig1.update_layout(showlegend=False)
            st.plotly_chart(plotly_dark_layout(fig1, "Retrieval Latency Comparison", height=280), use_container_width=True)
        with c_chart2:
            fig2 = px.bar(
                df_cmp,
                x="Mode",
                y=["Evidence Units", "Graph Units"],
                barmode="group",
                color_discrete_sequence=["#3b82f6", "#8b5cf6"],
            )
            st.plotly_chart(plotly_dark_layout(fig2, "Retrieved Units Breakdown", height=280), use_container_width=True)

        # Map evaluation CSV rows if this question was evaluated offline
        sys_map = {"baseline": "baseline", "graph_experimental": "graph_standalone", "graph_production": "graph_fallback"}
        qid = st.session_state.get("cmp_qid")
        cols = st.columns(3)
        for col, mode in zip(cols, ("baseline", "graph_experimental", "graph_production")):
            if mode not in results:
                with col:
                    st.error(f"No result for {mode}")
                continue
            eval_row = None
            if qid and per_q_rows:
                eval_row = next(
                    (row for row in per_q_rows if row.get("qid") == qid and row.get("system") == sys_map[mode]),
                    None,
                )
            _render_mode_column(col, mode, results[mode], eval_row=eval_row)


render()
