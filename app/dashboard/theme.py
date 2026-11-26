"""Shared dark theme styling, KPI cards, and Plotly chart helpers."""
from __future__ import annotations

import streamlit as st

DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at top right, rgba(99, 102, 241, 0.08), transparent 45%),
                radial-gradient(circle at bottom left, rgba(59, 130, 246, 0.06), transparent 45%),
                #0b0f19;
    color: #f1f5f9;
}

section[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid #1e293b;
}

.metric-card {
    background: linear-gradient(145deg, #111827 0%, #0f172a 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 10px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
}

.metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 6px;
}

.metric-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}

.metric-sub {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 4px;
}

.accent-blue { border-left: 3px solid #3b82f6; }
.accent-purple { border-left: 3px solid #8b5cf6; }
.accent-indigo { border-left: 3px solid #6366f1; }
.accent-emerald { border-left: 3px solid #10b981; }
.accent-amber { border-left: 3px solid #f59e0b; }

.evidence-card {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}

.badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-right: 6px;
    font-family: 'JetBrains Mono', monospace;
}

.badge-graph { background: rgba(139, 92, 246, 0.18); color: #c4b5fd; border: 1px solid rgba(139, 92, 246, 0.4); }
.badge-vector { background: rgba(59, 130, 246, 0.18); color: #93c5fd; border: 1px solid rgba(59, 130, 246, 0.4); }
.badge-hop { background: rgba(99, 102, 241, 0.18); color: #a5b4fc; border: 1px solid rgba(99, 102, 241, 0.35); }
.badge-warn { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.4); }
.badge-ok { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.4); }

.section-header {
    font-size: 1.05rem;
    font-weight: 600;
    color: #e2e8f0;
    padding-bottom: 6px;
    border-bottom: 1px solid #1e293b;
    margin-top: 12px;
    margin-bottom: 14px;
}

.hero-banner {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(59, 130, 246, 0.08));
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 18px;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(DARK_CSS, unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", accent: str = "indigo") -> None:
    st.markdown(
        f"""
        <div class="metric-card accent-{accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_dark_layout(fig, title: str = "", height: int = 340):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e2e8f0")),
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.65)",
        plot_bgcolor="rgba(11, 15, 25, 0.6)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
        height=height,
        margin=dict(l=36, r=20, t=44, b=36),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    )
    fig.update_xaxes(gridcolor="#1e293b", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1e293b", zerolinecolor="#334155")
    return fig
