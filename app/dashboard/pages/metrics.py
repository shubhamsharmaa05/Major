"""Page 5: Evaluation & Analytics (Research Benchmark vs Live Application Telemetry)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.dashboard.api_client import api_get, render_sidebar_status
from app.dashboard.theme import inject_theme, kpi_card, plotly_dark_layout


def render() -> None:
    inject_theme()
    render_sidebar_status()

    st.title("Evaluation & Analytics")
    st.caption(
        "Research evaluation metrics (offline HotpotQA 200-question benchmark) and live FastAPI telemetry are kept strictly separate."
    )

    tab_research, tab_live = st.tabs(
        ["Research Evaluation Results (Offline Benchmark)", "Live Application Usage Metrics (API Runtime)"]
    )

    # ------------------------------------------------------------------ TAB 1: RESEARCH EVALUATION
    with tab_research:
        ok_eval, eval_data = api_get("/evaluation/summary")
        if not ok_eval:
            st.error(eval_data)
        elif not eval_data.get("evaluation_available"):
            st.warning(
                "No offline evaluation CSV files found in `graphrag_work/results/` yet. "
                "Live metrics are shown on the second tab; benchmark metrics will appear here once evaluation runs."
            )
            st.code(
                "# Run full Gemini evaluation (requires GEMINI_API_KEY):\n"
                "python graphrag_full.py all --llm gemini\n\n"
                "# Or run retrieval-oracle evaluation without an API key:\n"
                "python graphrag_full.py run --llm mock\n"
                "python graphrag_full.py report --llm mock",
                language="bash",
            )
        else:
            tags = eval_data.get("cache_tags", [])
            st.info(
                f"Detected evaluation cache tags: **{', '.join(tags) if tags else 'none'}** · "
                f"Processed questions: **{eval_data.get('processed_questions', 0)} / {eval_data.get('dataset_questions', '?')}**"
            )

            has_test = bool(eval_data.get("main_test"))
            default_idx = 0 if has_test else 1
            split_choice = st.radio(
                "Dataset Split",
                ["Test Split (main_test.csv)", "All Questions (main_all.csv)"],
                index=default_idx,
                horizontal=True,
            )
            if not has_test:
                st.caption("Showing `main_all.csv` because fewer than `dev_n=20` test-split questions have been evaluated so far.")
            rows = eval_data.get("main_test") if split_choice.startswith("Test") else eval_data.get("main_all")
            if rows:
                df_main = pd.DataFrame(rows)
                st.markdown('<div class="section-header">Report-Ready Main Comparison Table</div>', unsafe_allow_html=True)
                st.dataframe(df_main.round(4), use_container_width=True, hide_index=True)

                metric_cols = [c for c in ["correctness", "f1", "faithfulness", "SFR_sent", "SFR_par", "fallback_rate"] if c in df_main.columns]
                melted = df_main.melt(id_vars=["system"], value_vars=metric_cols, var_name="Metric", value_name="Value")
                fig = px.bar(
                    melted,
                    x="Metric",
                    y="Value",
                    color="system",
                    barmode="group",
                    color_discrete_map={"baseline": "#3b82f6", "graph_standalone": "#8b5cf6", "graph_fallback": "#10b981"},
                )
                fig.update_yaxes(range=[0, 1.05])
                st.plotly_chart(plotly_dark_layout(fig, "Accuracy, Faithfulness, SFR & Fallback Rate"), use_container_width=True)

            # Retrieval latency & entity linking failure rate from per_question.csv
            per_q = eval_data.get("per_question")
            if per_q:
                df_pq = pd.DataFrame(per_q)
                st.markdown('<div class="section-header">Per-System Retrieval Latency & Entity Linking</div>', unsafe_allow_html=True)
                agg = (
                    df_pq.groupby("system", as_index=False)
                    .agg(
                        n=("qid", "count"),
                        mean_latency_s=("latency", "mean"),
                        p95_latency_s=("latency", lambda x: float(x.quantile(0.95))),
                        entity_linking_failure_rate=("linked", lambda x: float(1.0 - x.mean())),
                        fallback_rate=("fallback", "mean"),
                    )
                )
                agg.loc[agg["system"] == "baseline", "entity_linking_failure_rate"] = None
                st.dataframe(agg.round(4), use_container_width=True, hide_index=True)

            # Statistical tests
            stats_rows = eval_data.get("stats_test")
            if stats_rows:
                st.markdown('<div class="section-header">Statistical Significance (McNemar / Wilcoxon + Bonferroni)</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(stats_rows).round(4), use_container_width=True, hide_index=True)

            # Hop ablation
            ab_rows = eval_data.get("ablation_hops")
            if ab_rows:
                st.markdown('<div class="section-header">Hop Ablation (1–3 Hops)</div>', unsafe_allow_html=True)
                df_ab = pd.DataFrame(ab_rows)
                st.dataframe(df_ab.round(4), use_container_width=True, hide_index=True)

            # Error categories
            err_rows = eval_data.get("error_categories")
            if err_rows:
                st.markdown('<div class="section-header">Failure & Entity Linking Error Categories</div>', unsafe_allow_html=True)
                df_err = pd.DataFrame(err_rows)
                fig_err = px.bar(
                    df_err,
                    x="category",
                    y="count",
                    color="system",
                    barmode="group",
                    color_discrete_map={"baseline": "#3b82f6", "graph_standalone": "#8b5cf6", "graph_fallback": "#10b981"},
                )
                st.plotly_chart(plotly_dark_layout(fig_err, "Error Breakdown"), use_container_width=True)

    # ------------------------------------------------------------------ TAB 2: LIVE APPLICATION METRICS
    with tab_live:
        ok_m, m = api_get("/metrics")
        ok_h, h = api_get("/metrics/history", params={"limit": 200})
        if not ok_m:
            st.error(m)
            return

        total = m.get("total_queries", 0)
        graph_q = m.get("graph_queries", 0)
        link_rate = m.get("entity_linking_failure_rate")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Total Queries", str(total), f"Baseline: {m.get('baseline_queries', 0)} · GraphRAG: {graph_q}", "indigo")
        with c2:
            kpi_card(
                "Fallback Rate",
                f"{m.get('fallback_rate', 0) * 100:.1f}%" if graph_q > 0 else "N/A",
                f"{m.get('fallback_count', 0)} fallback(s) in {graph_q} graph queries",
                "amber",
            )
        with c3:
            kpi_card(
                "Entity Linking Failure Rate",
                f"{link_rate * 100:.1f}%" if link_rate is not None else "N/A",
                f"{m.get('linking_failed_count', 0)} failed / {graph_q} graph queries",
                "purple",
            )
        with c4:
            kpi_card(
                "P50 / P95 Latency",
                f"{m.get('p50_latency_ms', 0):.1f} / {m.get('p95_latency_ms', 0):.1f} ms" if total > 0 else "N/A",
                f"Avg: {m.get('avg_latency_ms', 0):.1f} ms",
                "blue",
            )

        if total == 0:
            st.info("No live queries have been served by the FastAPI backend yet. Run queries in **Query Playground** or **RAG Comparison**.")
        elif ok_h and h.get("items"):
            df_live = pd.DataFrame(h["items"])
            fig_live = px.scatter(
                df_live.reset_index(),
                x="index",
                y="total_latency_ms",
                color="mode",
                hover_data=["question", "fallback_used", "evidence_source"],
                color_discrete_map={"baseline": "#3b82f6", "graph_experimental": "#8b5cf6", "graph_production": "#10b981"},
            )
            st.plotly_chart(plotly_dark_layout(fig_live, "Live Query Latency Timeline (ms)"), use_container_width=True)
            st.dataframe(df_live, use_container_width=True, hide_index=True)


render()
