"""Streamlit platform entrypoint and Page 1: Overview."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.dashboard.api_client import api_get, render_sidebar_status
from app.dashboard.theme import inject_theme, kpi_card, plotly_dark_layout


def render_overview() -> None:
    inject_theme()
    health = render_sidebar_status()

    st.markdown(
        """
        <div class="hero-banner">
            <h1 style="margin:0;font-size:1.85rem;color:#f8fafc;">GraphRAG vs Vector RAG</h1>
            <p style="margin:6px 0 0 0;color:#cbd5e1;font-size:0.95rem;">
                Comparative Multi-Hop Retrieval and Evaluation Platform on HotpotQA
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ok_eval, eval_data = api_get("/evaluation/summary")
    ok_metrics, metrics_data = api_get("/metrics")
    ok_hist, hist_data = api_get("/metrics/history", params={"limit": 200})

    if not ok_eval:
        eval_data = {}
    if not ok_metrics:
        metrics_data = {}
    if not ok_hist:
        hist_data = {"items": []}

    gstats = (health or {}).get("graph_stats") or eval_data.get("graph_stats") or {}

    ds_total = eval_data.get("dataset_questions")
    processed_q = eval_data.get("processed_questions", 0)
    nodes = gstats.get("nodes")
    edges = gstats.get("edges")
    total_queries = metrics_data.get("total_queries") if ok_metrics else None
    avg_lat = metrics_data.get("avg_latency_ms") if ok_metrics else None
    graph_q = metrics_data.get("graph_queries", 0) if ok_metrics else 0
    fb_rate = metrics_data.get("fallback_rate") if ok_metrics else None

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "Dataset Questions",
            f"{ds_total:,}" if ds_total is not None else "Unavailable",
            "HotpotQA working_set.json",
            "indigo",
        )
    with c2:
        kpi_card(
            "Processed Questions",
            f"{processed_q:,}" if eval_data.get("evaluation_available") else "0 (Not Run)",
            "From research evaluation CSVs" if eval_data.get("evaluation_available") else "Run `graphrag_full.py run` to evaluate",
            "blue",
        )
    with c3:
        kpi_card(
            "Knowledge Graph Nodes",
            f"{nodes:,}" if nodes is not None else "Unavailable",
            f"Sentences indexed: {gstats.get('sentences', 'N/A')}",
            "purple",
        )
    with c4:
        kpi_card(
            "Knowledge Graph Edges",
            f"{edges:,}" if edges is not None else "Unavailable",
            f"Isolated frac: {gstats.get('isolated_frac', 'N/A')}",
            "purple",
        )

    c5, c6, c7 = st.columns(3)
    with c5:
        kpi_card(
            "Live Queries Executed",
            f"{total_queries:,}" if total_queries is not None else "Unavailable",
            f"Baseline: {metrics_data.get('baseline_queries', 0)} · Graph: {graph_q}",
            "emerald",
        )
    with c6:
        kpi_card(
            "Avg Live Query Latency",
            f"{avg_lat:.1f} ms" if (avg_lat is not None and (total_queries or 0) > 0) else "N/A (No queries yet)",
            f"P50: {metrics_data.get('p50_latency_ms', 0):.1f} ms · P95: {metrics_data.get('p95_latency_ms', 0):.1f} ms"
            if (total_queries or 0) > 0
            else "Execute queries in Playground to measure",
            "blue",
        )
    with c7:
        kpi_card(
            "Live GraphRAG Fallback Rate",
            f"{fb_rate * 100:.1f}%" if (fb_rate is not None and graph_q > 0) else "N/A (No graph queries)",
            f"Fallbacks: {metrics_data.get('fallback_count', 0)} / {graph_q} graph queries",
            "amber",
        )

    st.markdown('<div class="section-header">Performance & Telemetry Visuals</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    # Chart 1: Vector RAG vs GraphRAG performance (only from real evaluation CSVs)
    with col_left:
        main_rows = eval_data.get("main_test") or eval_data.get("main_all")
        if main_rows:
            df_main = pd.DataFrame(main_rows)
            split_label = "Test Split" if eval_data.get("main_test") else "All"
            melted = df_main.melt(
                id_vars=["system"],
                value_vars=[c for c in ["correctness", "f1", "faithfulness", "SFR_sent", "SFR_par"] if c in df_main.columns],
                var_name="Metric",
                value_name="Score",
            )
            fig = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="system",
                barmode="group",
                color_discrete_map={
                    "baseline": "#3b82f6",
                    "graph_standalone": "#8b5cf6",
                    "graph_fallback": "#10b981",
                },
            )
            fig.update_yaxes(range=[0, 1.05])
            st.plotly_chart(plotly_dark_layout(fig, f"Vector RAG vs GraphRAG Performance ({split_label})"), use_container_width=True)
        else:
            st.info(
                "**Vector RAG vs GraphRAG Performance:** Unavailable — no offline evaluation results found in "
                "`graphrag_work/results/`. Run `python graphrag_full.py all --llm gemini` (or `--llm mock` for "
                "retrieval-oracle metrics) to populate real benchmark data."
            )

    # Chart 2: Live Query Latency Comparison
    with col_right:
        hist_items = hist_data.get("items", [])
        if hist_items:
            df_h = pd.DataFrame(hist_items)
            fig_lat = px.box(
                df_h,
                x="mode",
                y="total_latency_ms",
                color="mode",
                points="all",
                color_discrete_map={
                    "baseline": "#3b82f6",
                    "graph_experimental": "#8b5cf6",
                    "graph_production": "#6366f1",
                },
            )
            fig_lat.update_layout(showlegend=False)
            st.plotly_chart(plotly_dark_layout(fig_lat, "Live Query Latency Comparison (ms)"), use_container_width=True)
        else:
            st.info(
                "**Query Latency Comparison:** No live queries executed in this API session yet. "
                "Run queries in **Query Playground** or **RAG Comparison** to record real latencies."
            )

    col_l2, col_r2 = st.columns(2)

    # Chart 3: Retrieval Mode Usage
    with col_l2:
        if ok_metrics and (metrics_data.get("total_queries", 0) > 0):
            usage_df = pd.DataFrame(
                [
                    {"Mode": "baseline", "Count": metrics_data.get("baseline_queries", 0)},
                    {"Mode": "graph_experimental", "Count": metrics_data.get("graph_experimental_queries", 0)},
                    {"Mode": "graph_production", "Count": metrics_data.get("graph_production_queries", 0)},
                ]
            )
            fig_use = px.pie(
                usage_df,
                names="Mode",
                values="Count",
                hole=0.52,
                color="Mode",
                color_discrete_map={
                    "baseline": "#3b82f6",
                    "graph_experimental": "#8b5cf6",
                    "graph_production": "#6366f1",
                },
            )
            st.plotly_chart(plotly_dark_layout(fig_use, "Live Retrieval Mode Usage"), use_container_width=True)
        else:
            st.info("**Retrieval Mode Usage:** No live queries recorded yet (`total_queries = 0`).")

    # Chart 4: Evaluation Metrics Snapshot / Retrieval Ablation
    with col_r2:
        ab_rows = eval_data.get("ablation_hops")
        if ab_rows:
            df_ab = pd.DataFrame(ab_rows)
            df_ab_all = df_ab[df_ab["type"] == "all"] if "type" in df_ab.columns else df_ab
            fig_ab = px.line(
                df_ab_all,
                x="hops",
                y="SFR_sent",
                color="system",
                markers=True,
                color_discrete_map={"graph_standalone": "#8b5cf6", "graph_fallback": "#10b981"},
            )
            fig_ab.update_xaxes(dtick=1)
            fig_ab.update_yaxes(range=[0, 1.05])
            st.plotly_chart(plotly_dark_layout(fig_ab, "Evaluation Metrics: Hop Ablation (SFR_sent)"), use_container_width=True)
        else:
            st.info(
                "**Evaluation Metrics:** Unavailable — `ablation_hops.csv` and `main_test.csv` have not been generated yet. "
                "See the **Evaluation & Analytics** page for details."
            )


st.set_page_config(
    page_title="GraphRAG vs Vector RAG Platform",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pg = st.navigation(
    [
        st.Page(render_overview, title="Overview", icon=":material/dashboard:", default=True),
        st.Page("pages/query.py", title="Query Playground", icon=":material/search:"),
        st.Page("pages/comparison.py", title="RAG Comparison", icon=":material/compare_arrows:"),
        st.Page("pages/graph.py", title="Knowledge Graph Explorer", icon=":material/hub:"),
        st.Page("pages/metrics.py", title="Evaluation & Analytics", icon=":material/analytics:"),
    ]
)
pg.run()
