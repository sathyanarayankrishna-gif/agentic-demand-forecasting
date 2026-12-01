"""
Agentic Demand Forecasting & Inventory Optimization Dashboard
Multi-Agent System: Forecaster → Uncertainty → Planner → Critic
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATA_FEATURES, RESULTS_DIR, LOGS_DIR,
    PILOT_STORES, FORECAST_HORIZON,
)


# ─── Page Config ───
st.set_page_config(
    page_title="Agentic Demand Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Custom CSS for Rich Design ───
st.markdown("""
<style>
/* ── Main background & font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

.stApp {
    font-family: 'Inter', sans-serif;
}

/* ── Header banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #01579b 100%);
    padding: 1.8rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.2rem;
    color: white;
    box-shadow: 0 4px 20px rgba(13,71,161,0.3);
}
.hero-banner h1 {
    font-size: 1.7rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.02em;
}
.hero-banner p {
    font-size: 0.88rem;
    opacity: 0.85;
    margin: 0;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 500;
    margin-right: 6px;
    color: white;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%);
    border: 1px solid #e3e8f0;
    border-radius: 10px;
    padding: 1.1rem 1.2rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 16px rgba(0,0,0,0.08);
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0.2rem 0;
}
.metric-label {
    font-size: 0.75rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 500;
}
.metric-delta {
    font-size: 0.78rem;
    font-weight: 500;
    margin-top: 0.2rem;
}
.delta-good { color: #16a34a; }
.delta-bad { color: #dc2626; }
.delta-neutral { color: #64748b; }

/* color variants */
.metric-blue .metric-value { color: #1e40af; }
.metric-green .metric-value { color: #15803d; }
.metric-orange .metric-value { color: #c2410c; }
.metric-purple .metric-value { color: #7e22ce; }
.metric-red .metric-value { color: #dc2626; }
.metric-teal .metric-value { color: #0f766e; }

/* ── Agent trace cards ── */
.agent-card {
    border-left: 4px solid;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    border-radius: 0 8px 8px 0;
    background: #f8fafc;
    font-size: 0.88rem;
}
.agent-forecaster { border-color: #2196F3; background: #eff6ff; }
.agent-uncertainty { border-color: #9C27B0; background: #faf5ff; }
.agent-planner { border-color: #4CAF50; background: #f0fdf4; }
.agent-critic { border-color: #FF9800; background: #fff7ed; }
.agent-router { border-color: #607D8B; background: #f1f5f9; }
.agent-summary { border-color: #FFC107; background: #fefce8; }
.agent-name {
    font-weight: 600;
    font-size: 0.82rem;
    margin-bottom: 0.2rem;
}

/* ── Info boxes ── */
.info-box {
    background: linear-gradient(135deg, #eff6ff 0%, #f0f9ff 100%);
    border: 1px solid #bfdbfe;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.6rem 0;
    font-size: 0.88rem;
    color: #1e3a5f;
}
.info-box-green {
    background: linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%);
    border-color: #86efac;
    color: #14532d;
}
.info-box-amber {
    background: linear-gradient(135deg, #fffbeb 0%, #fef9c3 100%);
    border-color: #fcd34d;
    color: #78350f;
}

/* ── Section headers ── */
.section-header {
    font-size: 1.05rem;
    font-weight: 600;
    color: #1e293b;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #e2e8f0;
    margin: 1.2rem 0 0.8rem 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
[data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSelectbox label, [data-testid="stSidebar"] p {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #334155;
    color: #f1f5f9;
    border-color: #475569;
}

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #f1f5f9;
    padding: 4px;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.88rem;
    padding: 8px 16px;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 1.5rem;
    color: #94a3b8;
    font-size: 0.78rem;
    border-top: 1px solid #e2e8f0;
    margin-top: 2rem;
}
.footer a { color: #64748b; text-decoration: none; }

/* ── Hide default header ── */
header[data-testid="stHeader"] { background: transparent; }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ───

def metric_card(label, value, delta=None, delta_type="neutral", color="blue"):
    delta_html = ""
    if delta:
        cls = f"delta-{delta_type}"
        arrow = "↑" if delta_type == "good" else ("↓" if delta_type == "bad" else "→")
        delta_html = f'<div class="metric-delta {cls}">{arrow} {delta}</div>'
    return f"""
    <div class="metric-card metric-{color}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    """

def agent_card(agent_type, name, message):
    return f"""
    <div class="agent-card agent-{agent_type}">
        <div class="agent-name">{name}</div>
        {message}
    </div>
    """


# ─── Data Loading ───

ROOT_DIR = Path(__file__).parent.parent  # repo root

@st.cache_data
def load_data():
    """Load feature data - tries full parquet first, then sample.
    Checks both the configured path and repo root (for flat uploads).
    """
    for name in ["m5_features.parquet", "m5_sample.parquet"]:
        for folder in [DATA_FEATURES, ROOT_DIR]:
            path = folder / name
            if path.exists():
                df = pd.read_parquet(path)
                df["date"] = pd.to_datetime(df["date"])
                return df, name
    return None, None

@st.cache_data
def load_results(filename):
    for folder in [RESULTS_DIR, ROOT_DIR]:
        path = folder / filename
        if path.exists() and path.stat().st_size > 10:
            try:
                return pd.read_csv(path)
            except pd.errors.EmptyDataError:
                continue
    return None

def load_pipeline_log(item_id, store_id):
    path = LOGS_DIR / f"pipeline_{item_id}_{store_id}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


df, data_source = load_data()
HAS_FULL_DATA = df is not None

if not HAS_FULL_DATA:
    df = pd.DataFrame(columns=["item_id", "store_id", "date", "sales", "split",
                                "rolling_mean_7", "rolling_std_7"])

pipeline_res = load_results("pipeline_results.csv")


# ─── Hero Banner ───
st.markdown("""
<div class="hero-banner">
    <h1>📊 Agentic Demand Forecasting & Inventory Optimization</h1>
    <p>Multi-Agent AI System for Intelligent Supply Chain Decisions</p>
    <div style="margin-top: 0.6rem;">
        <span class="hero-badge">🤖 4 AI Agents</span>
        <span class="hero-badge">📦 Multi-Store Forecasting</span>
        <span class="hero-badge">🔗 LangGraph Orchestration</span>
        <span class="hero-badge">📈 XGBoost + LightGBM</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ───
with st.sidebar:
    st.markdown("### 🎛️ Controls")
    st.markdown("---")

    if HAS_FULL_DATA:
        stores = sorted(df["store_id"].unique())
        selected_store = st.selectbox("🏪 Select Store", stores, index=0)

        items = sorted(df[df["store_id"] == selected_store]["item_id"].unique())
        selected_item = st.selectbox("📦 Select Item", items, index=0)
    else:
        if pipeline_res is not None and "store_id" in pipeline_res.columns:
            stores = sorted(pipeline_res["store_id"].unique())
            selected_store = st.selectbox("🏪 Select Store", stores, index=0)
            items = sorted(pipeline_res[pipeline_res["store_id"] == selected_store]["item_id"].unique())
            selected_item = st.selectbox("📦 Select Item", items, index=0)
        else:
            selected_store = st.text_input("Store ID", "CA_1")
            selected_item = st.text_input("Item ID", "HOBBIES_1_001")

    st.markdown("---")
    st.markdown("### 🔍 Ask the System")
    user_query = st.text_input(
        "Natural language query",
        placeholder="e.g., forecast next 14 days",
        label_visibility="collapsed",
    )
    if user_query:
        st.info("🤖 In the full system, this query is parsed by the LLM and routed to the appropriate agent.")

    st.markdown("---")
    st.markdown("### ℹ️ System Info")
    if data_source:
        source_label = "Full Dataset" if data_source == "m5_features.parquet" else "Sample Dataset"
        st.success(f"📂 {source_label}")
    else:
        st.warning("⚠️ No feature data loaded")

    st.markdown(f"**Store:** `{selected_store}`")
    st.markdown(f"**Item:** `{selected_item}`")

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; color: #94a3b8; font-size: 0.72rem; padding: 0.5rem;">
        IIT Roorkee PG Certification<br>
        Capstone Project 2026
    </div>
    """, unsafe_allow_html=True)


# ─── Tabs ───
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Forecast View",
    "📦 Inventory & Planning",
    "🤖 Agent Workflow",
    "⚡ Shock Simulator",
    "📊 Model Evaluation",
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — FORECAST VIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:

    # ── Dynamic Metrics from pipeline_results.csv ──
    if pipeline_res is not None and len(pipeline_res) > 0:
        st.markdown('<div class="section-header">🏆 Pipeline Performance (Aggregated from Results)</div>',
                    unsafe_allow_html=True)

        avg_xgb_mae = pipeline_res["xgboost_mae"].mean()
        avg_lgb_mae = pipeline_res["lightgbm_mae"].mean()
        avg_naive_mae = pipeline_res["naive_mae"].mean()
        avg_coverage = pipeline_res["coverage_95"].mean() if "coverage_95" in pipeline_res.columns else 0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(metric_card("XGBoost MAE", f"{avg_xgb_mae:.3f}", color="blue"),
                        unsafe_allow_html=True)
        with c2:
            st.markdown(metric_card("LightGBM MAE", f"{avg_lgb_mae:.3f}", color="green"),
                        unsafe_allow_html=True)
        with c3:
            st.markdown(metric_card("Naive MAE", f"{avg_naive_mae:.3f}", color="orange"),
                        unsafe_allow_html=True)
        with c4:
            st.markdown(metric_card("Conformal Coverage", f"{avg_coverage:.1%}",
                                    "Target: 95%", "good" if avg_coverage >= 0.94 else "neutral", "purple"),
                        unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Sales Time Series Chart ──
    if HAS_FULL_DATA:
        st.markdown(f'<div class="section-header">📈 Sales History: {selected_item} @ {selected_store}</div>',
                    unsafe_allow_html=True)

        item_data = df[
            (df["item_id"] == selected_item) &
            (df["store_id"] == selected_store)
        ].sort_values("date")

        if len(item_data) == 0:
            st.markdown('<div class="info-box-amber">⚠️ No data available for this item-store combination in the sample dataset.</div>',
                        unsafe_allow_html=True)
        else:
            train = item_data[item_data["split"] == "train"]
            val = item_data[item_data["split"] == "val"]
            test = item_data[item_data["split"] == "test"]
            recent_train = train.tail(90)

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=recent_train["date"], y=recent_train["sales"],
                mode="lines", name="Train (last 90d)",
                line=dict(color="#3b82f6", width=1.5),
                hovertemplate="Date: %{x}<br>Sales: %{y}<extra>Train</extra>",
            ))

            if len(val) > 0:
                fig.add_trace(go.Scatter(
                    x=val["date"], y=val["sales"],
                    mode="lines", name="Validation",
                    line=dict(color="#22c55e", width=1.5),
                    hovertemplate="Date: %{x}<br>Sales: %{y}<extra>Val</extra>",
                ))

            if len(test) > 0:
                fig.add_trace(go.Scatter(
                    x=test["date"], y=test["sales"],
                    mode="lines", name="Test",
                    line=dict(color="#f59e0b", width=1.5),
                    hovertemplate="Date: %{x}<br>Sales: %{y}<extra>Test</extra>",
                ))

            if "rolling_mean_7" in item_data.columns:
                fig.add_trace(go.Scatter(
                    x=val["date"], y=val["rolling_mean_7"],
                    mode="lines", name="7-day Rolling Mean",
                    line=dict(color="#ec4899", width=2.5, dash="dash"),
                ))

                if "rolling_std_7" in item_data.columns:
                    upper = val["rolling_mean_7"] + 2 * val["rolling_std_7"]
                    lower = (val["rolling_mean_7"] - 2 * val["rolling_std_7"]).clip(lower=0)
                    fig.add_trace(go.Scatter(
                        x=val["date"], y=upper, mode="lines",
                        line=dict(width=0), showlegend=False,
                    ))
                    fig.add_trace(go.Scatter(
                        x=val["date"], y=lower, mode="lines",
                        line=dict(width=0), fill="tonexty",
                        fillcolor="rgba(236,72,153,0.12)",
                        name="95% Confidence Band",
                    ))

            # add vertical lines for split boundaries
            fig.add_vline(x=pd.Timestamp("2016-03-28"), line_dash="dot",
                          line_color="#94a3b8", annotation_text="Val Start")
            fig.add_vline(x=pd.Timestamp("2016-05-23"), line_dash="dot",
                          line_color="#94a3b8", annotation_text="Test Start")

            fig.update_layout(
                height=480,
                margin=dict(l=20, r=20, t=10, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, bgcolor="rgba(0,0,0,0)"),
                xaxis_title="", yaxis_title="Daily Sales",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#f1f5f9", showgrid=True),
                yaxis=dict(gridcolor="#f1f5f9", showgrid=True),
                hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)

            # item stats cards
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.markdown(metric_card("Avg Daily Sales", f"{item_data['sales'].mean():.1f}", color="blue"),
                            unsafe_allow_html=True)
            with mc2:
                st.markdown(metric_card("Peak Sales", f"{item_data['sales'].max():.0f}", color="green"),
                            unsafe_allow_html=True)
            with mc3:
                st.markdown(metric_card("Zero-Sale Days", f"{(item_data['sales'] == 0).mean():.0%}", color="orange"),
                            unsafe_allow_html=True)
            with mc4:
                st.markdown(metric_card("Volatility (σ)", f"{item_data['sales'].std():.1f}", color="purple"),
                            unsafe_allow_html=True)

    # ── Pipeline Results for Selected Item ──
    if pipeline_res is not None:
        item_res = pipeline_res[
            (pipeline_res["item_id"] == selected_item) &
            (pipeline_res["store_id"] == selected_store)
        ]
        if len(item_res) > 0:
            st.markdown(f'<div class="section-header">🎯 Model Predictions: {selected_item} @ {selected_store}</div>',
                        unsafe_allow_html=True)

            row = item_res.iloc[0]

            # prediction comparison chart
            fig_pred = go.Figure()
            models = ["Actual", "XGBoost", "LightGBM", "Naive"]
            values = [row["actual_mean"], row["xgboost_pred"],
                      row["lightgbm_pred"], row["naive_pred"]]
            colors = ["#3b82f6", "#22c55e", "#f59e0b", "#94a3b8"]

            fig_pred.add_trace(go.Bar(
                x=models, y=values,
                marker_color=colors,
                marker_line_color=["#1d4ed8", "#15803d", "#d97706", "#64748b"],
                marker_line_width=1.5,
                text=[f"{v:.2f}" for v in values],
                textposition="outside",
                textfont=dict(size=14, color="#1e293b"),
            ))

            # conformal interval band
            fig_pred.add_shape(
                type="rect", x0=-0.4, x1=0.4,
                y0=row["conformal_lower"], y1=row["conformal_upper"],
                fillcolor="rgba(59,130,246,0.08)",
                line=dict(color="rgba(59,130,246,0.3)", width=1, dash="dot"),
            )
            fig_pred.add_annotation(
                x=0, y=row["conformal_upper"],
                text=f"95% CI: [{row['conformal_lower']:.1f}, {row['conformal_upper']:.1f}]",
                showarrow=False, yshift=12,
                font=dict(size=11, color="#64748b"),
            )

            fig_pred.update_layout(
                height=380,
                margin=dict(l=20, r=20, t=10, b=20),
                yaxis_title="Mean Daily Sales",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(gridcolor="#f1f5f9"),
            )
            st.plotly_chart(fig_pred, use_container_width=True)

    # forecast comparison table
    fc_comp = load_results("forecast_comparison.csv")
    if fc_comp is not None:
        with st.expander("📋 Detailed Model Comparison Table", expanded=False):
            st.dataframe(fc_comp, use_container_width=True, height=200)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — INVENTORY & PLANNING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.markdown(f'<div class="section-header">📦 Inventory Decisions: {selected_item} @ {selected_store}</div>',
                unsafe_allow_html=True)

    inv_results = load_results("inventory_simulation.csv")
    if inv_results is not None:
        item_inv = inv_results[
            (inv_results["item_id"] == selected_item) &
            (inv_results["store_id"] == selected_store)
        ]
        if len(item_inv) > 0:
            for _, row in item_inv.iterrows():
                policy = row["policy"]
                with st.expander(f"📋 Policy: {policy}", expanded=True):
                    pc1, pc2, pc3, pc4 = st.columns(4)
                    with pc1:
                        sl = row['service_level']
                        sl_color = "green" if sl >= 0.95 else ("orange" if sl >= 0.90 else "red")
                        st.markdown(metric_card("Service Level", f"{sl:.1%}", color=sl_color),
                                    unsafe_allow_html=True)
                    with pc2:
                        so = row['stockout_rate']
                        so_color = "green" if so <= 0.05 else ("orange" if so <= 0.10 else "red")
                        st.markdown(metric_card("Stockout Rate", f"{so:.1%}", color=so_color),
                                    unsafe_allow_html=True)
                    with pc3:
                        st.markdown(metric_card("Total Cost", f"${row['total_cost']:,.0f}", color="blue"),
                                    unsafe_allow_html=True)
                    with pc4:
                        st.markdown(metric_card("Orders Placed", f"{row['orders_placed']:.0f}", color="purple"),
                                    unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">No inventory simulation results for this item-store combination.</div>',
                        unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">Inventory simulation data not available for the deployed version.</div>',
                    unsafe_allow_html=True)

    # agent-recommended levels
    if pipeline_res is not None:
        item_res = pipeline_res[
            (pipeline_res["item_id"] == selected_item) &
            (pipeline_res["store_id"] == selected_store)
        ]
        if len(item_res) > 0 and "safety_stock" in item_res.columns:
            st.markdown('<div class="section-header">🤖 Agent-Recommended Inventory Levels</div>',
                        unsafe_allow_html=True)
            row = item_res.iloc[0]
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                st.markdown(metric_card("Safety Stock", f"{row['safety_stock']:.0f} units",
                                        "Newsvendor model", "neutral", "blue"), unsafe_allow_html=True)
            with ic2:
                st.markdown(metric_card("Reorder Point", f"{row['reorder_point']:.0f} units",
                                        "Lead time: 3 days", "neutral", "green"), unsafe_allow_html=True)
            with ic3:
                st.markdown(metric_card("95% Coverage", f"{row['coverage_95']:.1%}",
                                        "Conformal intervals", "good", "purple"), unsafe_allow_html=True)

    # inventory parameters info
    with st.expander("⚙️ Inventory Simulation Parameters"):
        st.markdown("""
        | Parameter | Value | Description |
        |-----------|-------|-------------|
        | Lead Time | 3 days | Time from order to delivery |
        | Service Level Target | 95% | Probability of not stocking out |
        | Holding Cost | $0.05/unit/day | Cost of keeping inventory |
        | Stockout Cost | $2.50/unit | Cost of a lost sale |
        | Forecast Horizon | 28 days | Planning window |
        """)

    log = load_pipeline_log(selected_item, selected_store)
    if log and "plans" in log:
        st.markdown('<div class="section-header">📝 Latest Plan</div>', unsafe_allow_html=True)
        for plan in log["plans"]:
            st.json(plan)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — AGENT WORKFLOW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.markdown('<div class="section-header">🤖 Multi-Agent Pipeline Workflow</div>',
                unsafe_allow_html=True)

    # agent architecture diagram
    st.markdown("""
    <div class="info-box-green">
        <strong>LangGraph Orchestration:</strong> Four specialized AI agents work together in a directed graph.
        Each agent handles one part of the forecasting pipeline, and the Critic agent can send work
        back for revision (up to 2 times).
    </div>
    """, unsafe_allow_html=True)

    # visual pipeline flow
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        st.markdown(metric_card("1. Forecaster", "XGB + LGB", "27 features", "neutral", "blue"),
                    unsafe_allow_html=True)
    with fc2:
        st.markdown(metric_card("2. Uncertainty", "Conformal", "95% coverage", "neutral", "purple"),
                    unsafe_allow_html=True)
    with fc3:
        st.markdown(metric_card("3. Planner", "Newsvendor", "Safety stock", "neutral", "green"),
                    unsafe_allow_html=True)
    with fc4:
        st.markdown(metric_card("4. Critic", "Quality Check", "Max 2 revisions", "neutral", "orange"),
                    unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    log = load_pipeline_log(selected_item, selected_store)
    if log:
        st.markdown(f'<div class="section-header">📋 Agent Log: {selected_item} @ {selected_store}</div>',
                    unsafe_allow_html=True)
        st.markdown(f"**Revision Count:** {log.get('revision_count', 0)}")

        for entry in log.get("log", []):
            if "[Forecaster]" in entry:
                st.markdown(agent_card("forecaster", "🔵 Forecaster Agent", entry), unsafe_allow_html=True)
            elif "[Uncertainty]" in entry:
                st.markdown(agent_card("uncertainty", "🟣 Uncertainty Agent", entry), unsafe_allow_html=True)
            elif "[Planner]" in entry:
                st.markdown(agent_card("planner", "🟢 Planner Agent", entry), unsafe_allow_html=True)
            elif "[Critic]" in entry:
                st.markdown(agent_card("critic", "🟠 Critic Agent", entry), unsafe_allow_html=True)
            elif "[Router]" in entry:
                st.markdown(agent_card("router", "⚪ Router", entry), unsafe_allow_html=True)
            elif "[Summary]" in entry:
                st.markdown(agent_card("summary", "🟡 Summary", entry), unsafe_allow_html=True)
            else:
                st.markdown(f"&nbsp;&nbsp;&nbsp;{entry}")

        if log.get("summary"):
            st.divider()
            st.subheader("Final Summary")
            st.write(log["summary"])
    else:
        # show example agent trace
        st.markdown(f'<div class="section-header">📋 Sample Agent Trace</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-box-amber">Agent trace logs are generated during the full pipeline run. Below is a representative example of the agent workflow.</div>',
                    unsafe_allow_html=True)

        st.markdown(agent_card("forecaster", "🔵 Forecaster Agent",
            "Training XGBoost + LightGBM on 27 engineered features (lag, rolling, price, weather, time, events). "
            "Evaluating against seasonal naive baseline on validation set."),
            unsafe_allow_html=True)

        st.markdown(agent_card("uncertainty", "🟣 Uncertainty Agent",
            "Computing conformal prediction intervals using split-conformal method. "
            "Calibrating coverage against the target service level."),
            unsafe_allow_html=True)

        st.markdown(agent_card("planner", "🟢 Planner Agent",
            "Computing safety stock via newsvendor model (lead time: 3 days, service level: 95%). "
            "Comparing (s,Q) vs (s,S) inventory policies based on forecast uncertainty."),
            unsafe_allow_html=True)

        st.markdown(agent_card("critic", "🟠 Critic Agent",
            "Quality review: Checking WAPE threshold ✓ | Validating conformal coverage ✓ | "
            "Scanning for demand anomalies ✓ | Verdict: APPROVED"),
            unsafe_allow_html=True)

        st.markdown(agent_card("summary", "🟡 Pipeline Summary",
            "Pipeline complete. Results written to results/ directory. "
            "See Forecast View and Model Evaluation tabs for detailed metrics."),
            unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — SHOCK SIMULATOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.markdown('<div class="section-header">⚡ Demand Shock Simulator</div>', unsafe_allow_html=True)

    shocks = load_results("shock_detection.csv")
    if shocks is not None:
        st.markdown('<div class="info-box-green">✅ Shock detection data loaded from pipeline run.</div>',
                    unsafe_allow_html=True)

        # shock summary cards
        shock_counts = shocks["type"].value_counts()
        sc_cols = st.columns(len(shock_counts))
        shock_colors = ["orange", "red", "blue", "purple"]
        for i, (stype, count) in enumerate(shock_counts.items()):
            with sc_cols[i]:
                st.markdown(metric_card(stype, str(count), "detections",
                                        "neutral", shock_colors[i % len(shock_colors)]),
                            unsafe_allow_html=True)

        with st.expander("📋 All Detected Shocks", expanded=False):
            st.dataframe(shocks, use_container_width=True, height=300)

    if HAS_FULL_DATA:
        st.markdown('<div class="section-header">🎮 Interactive Shock Simulator</div>',
                    unsafe_allow_html=True)

        sim_c1, sim_c2 = st.columns(2)
        with sim_c1:
            shock_type = st.selectbox(
                "Shock Type",
                ["None", "Demand Spike (2x)", "Demand Drop (50%)", "Zero Demand (3 days)"],
                help="Simulate different demand shock scenarios"
            )
        with sim_c2:
            shock_magnitude = st.slider("Magnitude", 0.5, 5.0, 2.0, 0.1,
                                        help="How severe is the shock?")

        item_data = df[
            (df["item_id"] == selected_item) &
            (df["store_id"] == selected_store) &
            (df["split"] == "val")
        ].sort_values("date")

        if len(item_data) > 0:
            original = item_data["sales"].values.copy().astype(float)
            shocked = original.copy()

            if shock_type == "Demand Spike (2x)":
                mid = len(shocked) // 2
                shocked[mid:mid+7] = shocked[mid:mid+7] * shock_magnitude
            elif shock_type == "Demand Drop (50%)":
                mid = len(shocked) // 2
                shocked[mid:mid+7] = shocked[mid:mid+7] * (1 / max(shock_magnitude, 0.1))
            elif shock_type == "Zero Demand (3 days)":
                mid = len(shocked) // 2
                shocked[mid:mid+3] = 0

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=item_data["date"], y=original,
                mode="lines", name="Original Demand",
                line=dict(color="#3b82f6", width=2),
                fill="tozeroy", fillcolor="rgba(59,130,246,0.06)",
            ))
            fig.add_trace(go.Scatter(
                x=item_data["date"], y=shocked,
                mode="lines", name="Shocked Demand",
                line=dict(color="#ef4444", width=2.5),
            ))

            if shock_type != "None":
                mid = len(shocked) // 2
                dur = 3 if "Zero" in shock_type else 7
                fig.add_vrect(
                    x0=item_data["date"].iloc[mid], x1=item_data["date"].iloc[min(mid+dur, len(item_data)-1)],
                    fillcolor="rgba(239,68,68,0.08)", line_width=0,
                    annotation_text="Shock Window", annotation_position="top left",
                )

            fig.update_layout(
                height=420,
                margin=dict(l=20, r=20, t=10, b=20),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#f1f5f9"), yaxis=dict(gridcolor="#f1f5f9"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)

            # impact metrics
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                st.markdown(metric_card("Original Avg", f"{original.mean():.1f}", color="blue"),
                            unsafe_allow_html=True)
            with ic2:
                delta = shocked.mean() - original.mean()
                dtype = "bad" if delta < 0 else "good" if delta > 0 else "neutral"
                st.markdown(metric_card("Shocked Avg", f"{shocked.mean():.1f}",
                                        f"{delta:+.1f}", dtype, "red" if delta < 0 else "green"),
                            unsafe_allow_html=True)
            with ic3:
                pct = (delta / max(original.mean(), 0.01)) * 100
                st.markdown(metric_card("Impact", f"{pct:+.1f}%", color="orange"),
                            unsafe_allow_html=True)

    elif shocks is None:
        st.markdown('<div class="info-box">No shock data available. Run the full pipeline to generate shock detection results.</div>',
                    unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 5 — MODEL EVALUATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab5:
    st.markdown('<div class="section-header">📊 Comprehensive Model Evaluation</div>',
                unsafe_allow_html=True)

    fc_comp = load_results("forecast_comparison.csv")
    if fc_comp is not None:
        st.markdown("**Forecast Model Comparison (Validation Set)**")
        st.dataframe(fc_comp, use_container_width=True, height=200)

    cal = load_results("calibration.csv")
    if cal is not None:
        st.markdown('<div class="section-header">🎯 Uncertainty Calibration</div>',
                    unsafe_allow_html=True)
        st.dataframe(cal, use_container_width=True, height=200)

    inv = load_results("inventory_simulation.csv")
    if inv is not None:
        st.markdown('<div class="section-header">📦 Inventory Policy Comparison</div>',
                    unsafe_allow_html=True)

        summary = inv.groupby("policy").agg({
            "service_level": "mean",
            "stockout_rate": "mean",
            "total_cost": "mean",
        }).round(4)
        st.dataframe(summary, use_container_width=True)

        fig = px.bar(
            summary.reset_index(),
            x="policy", y="service_level",
            title="Service Level by Policy",
            color="policy",
            color_discrete_sequence=["#3b82f6", "#22c55e", "#f59e0b", "#8b5cf6"],
        )
        fig.update_layout(
            height=350, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor="#f1f5f9"),
        )
        st.plotly_chart(fig, use_container_width=True)

    shocks = load_results("shock_detection.csv")
    if shocks is not None:
        st.markdown('<div class="section-header">⚡ Demand Shock Summary</div>',
                    unsafe_allow_html=True)
        shock_summary = shocks["type"].value_counts().reset_index()
        shock_summary.columns = ["Shock Type", "Count"]

        fig_shock = px.pie(shock_summary, values="Count", names="Shock Type",
                           title="Shock Types Distribution",
                           color_discrete_sequence=["#f59e0b", "#ef4444", "#3b82f6", "#8b5cf6"])
        fig_shock.update_layout(height=350)
        st.plotly_chart(fig_shock, use_container_width=True)

    # feature importance
    xgb_imp = load_results("xgboost_feature_importance.csv")
    lgb_imp = load_results("lightgbm_feature_importance.csv")

    if xgb_imp is not None or lgb_imp is not None:
        st.markdown('<div class="section-header">🏗️ Feature Importance (27 Engineered Features)</div>',
                    unsafe_allow_html=True)
        fi_col1, fi_col2 = st.columns(2)

        if xgb_imp is not None:
            with fi_col1:
                feat_col = [c for c in xgb_imp.columns if c.lower() in ("feature", "feature_name", "name")][0] if any(c.lower() in ("feature", "feature_name", "name") for c in xgb_imp.columns) else xgb_imp.columns[0]
                imp_col = [c for c in xgb_imp.columns if c != feat_col][0]
                top_xgb = xgb_imp.nlargest(15, imp_col)
                fig_xgb = px.bar(top_xgb, x=imp_col, y=feat_col,
                                 orientation="h", title="XGBoost Top 15",
                                 color_discrete_sequence=["#3b82f6"])
                fig_xgb.update_layout(height=400, yaxis=dict(autorange="reversed"),
                                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_xgb, use_container_width=True)

        if lgb_imp is not None:
            with fi_col2:
                feat_col = [c for c in lgb_imp.columns if c.lower() in ("feature", "feature_name", "name")][0] if any(c.lower() in ("feature", "feature_name", "name") for c in lgb_imp.columns) else lgb_imp.columns[0]
                imp_col = [c for c in lgb_imp.columns if c != feat_col][0]
                top_lgb = lgb_imp.nlargest(15, imp_col)
                fig_lgb = px.bar(top_lgb, x=imp_col, y=feat_col,
                                 orientation="h", title="LightGBM Top 15",
                                 color_discrete_sequence=["#22c55e"])
                fig_lgb.update_layout(height=400, yaxis=dict(autorange="reversed"),
                                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_lgb, use_container_width=True)

    if fc_comp is None and cal is None and inv is None:
        st.markdown('<div class="info-box">No evaluation results available. Run the full pipeline to generate model evaluation metrics.</div>',
                    unsafe_allow_html=True)


# ─── Footer ───
st.markdown("""
<div class="footer">
    <strong>Agentic Demand Forecasting & Inventory Optimization</strong><br>
    IIT Roorkee — PG Certification in Gen AI, Agentic AI and ML for Engineers<br>
    Capstone Project · Team of 6 · November 2026
</div>
""", unsafe_allow_html=True)
