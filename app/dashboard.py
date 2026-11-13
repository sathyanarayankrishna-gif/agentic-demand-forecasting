"""
streamlit dashboard for the demand forecasting system
run with: streamlit run app/dashboard.py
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


# page setup
st.set_page_config(
    page_title="Agentic Demand Forecasting",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Agentic Demand Forecasting & Inventory Optimization")
st.caption("Multi-Agent System | Forecaster → Uncertainty → Planner → Critic")


# load data

@st.cache_data
def load_data():
    path = DATA_FEATURES / "m5_features.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        return df
    return None

@st.cache_data
def load_results(filename):
    path = RESULTS_DIR / filename
    if path.exists() and path.stat().st_size > 10:
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return None
    return None

def load_pipeline_log(item_id, store_id):
    path = LOGS_DIR / f"pipeline_{item_id}_{store_id}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


df = load_data()
HAS_FULL_DATA = df is not None
if not HAS_FULL_DATA:
    df = pd.DataFrame(columns=["item_id", "store_id", "date", "sales", "split",
                                "rolling_mean_7", "rolling_std_7"])


# sidebar - pick item and store

st.sidebar.header("Controls")

if HAS_FULL_DATA:
    stores = sorted(df["store_id"].unique())
    selected_store = st.sidebar.selectbox("Store", stores, index=0)
    items = sorted(df[df["store_id"] == selected_store]["item_id"].unique())
    selected_item = st.sidebar.selectbox("Item", items, index=0)
else:
    pipeline_res = load_results("pipeline_results.csv")
    if pipeline_res is not None and "store_id" in pipeline_res.columns:
        stores = sorted(pipeline_res["store_id"].unique())
        selected_store = st.sidebar.selectbox("Store", stores, index=0)
        items = sorted(pipeline_res[pipeline_res["store_id"] == selected_store]["item_id"].unique())
        selected_item = st.sidebar.selectbox("Item", items, index=0)
    else:
        selected_store = st.sidebar.text_input("Store ID", "CA_1")
        selected_item = st.sidebar.text_input("Item ID", "HOBBIES_1_001")

st.sidebar.divider()
st.sidebar.subheader("Ask the System")
user_query = st.sidebar.text_input(
    "Natural language query",
    placeholder="e.g., forecast next 14 days",
)
if user_query:
    st.sidebar.info(
        "In the full system, this gets parsed by the LLM "
        "and routed to the right agent."
    )


# tabs

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Forecast View",
    "📦 Inventory View",
    "🤖 Agent Trace",
    "⚡ Shock Simulator",
    "📊 Evaluation",
])


# tab 1 - forecast view
with tab1:
    st.subheader(f"Sales Forecast: {selected_item} @ {selected_store}")

    item_data = df[
        (df["item_id"] == selected_item) &
        (df["store_id"] == selected_store)
    ].sort_values("date")

    if len(item_data) == 0:
        st.warning("No data for this combo.")
    else:
        train = item_data[item_data["split"] == "train"]
        val = item_data[item_data["split"] == "val"]
        test = item_data[item_data["split"] == "test"]

        # only show last 90 days of train so chart isnt too crowded
        recent_train = train.tail(90)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=recent_train["date"], y=recent_train["sales"],
            mode="lines", name="Actuals (Train)",
            line=dict(color="#2196F3", width=1.5),
        ))

        if len(val) > 0:
            fig.add_trace(go.Scatter(
                x=val["date"], y=val["sales"],
                mode="lines", name="Actuals (Val)",
                line=dict(color="#4CAF50", width=1.5),
            ))

        if len(test) > 0:
            fig.add_trace(go.Scatter(
                x=test["date"], y=test["sales"],
                mode="lines", name="Actuals (Test)",
                line=dict(color="#FF9800", width=1.5),
            ))

        # show rolling mean as a rough forecast proxy
        if "rolling_mean_7" in item_data.columns:
            fig.add_trace(go.Scatter(
                x=val["date"], y=val["rolling_mean_7"],
                mode="lines", name="7-day Rolling Mean",
                line=dict(color="#E91E63", width=2, dash="dash"),
            ))

            # confidence band using +/- 2 std devs
            if "rolling_std_7" in item_data.columns:
                upper = val["rolling_mean_7"] + 2 * val["rolling_std_7"]
                lower = (val["rolling_mean_7"] - 2 * val["rolling_std_7"]).clip(lower=0)
                fig.add_trace(go.Scatter(
                    x=val["date"], y=upper,
                    mode="lines", line=dict(width=0),
                    showlegend=False,
                ))
                fig.add_trace(go.Scatter(
                    x=val["date"], y=lower,
                    mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(233,30,99,0.15)",
                    name="95% Confidence Band",
                ))

        fig.update_layout(
            height=450,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            xaxis_title="Date",
            yaxis_title="Daily Sales",
        )
        st.plotly_chart(fig, use_container_width=True)

        # quick stats
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg Daily Sales", f"{item_data['sales'].mean():.1f}")
        col2.metric("Max Sales", f"{item_data['sales'].max():.0f}")
        col3.metric("Zero-Sale Days", f"{(item_data['sales'] == 0).mean():.0%}")
        col4.metric("Sales Volatility", f"{item_data['sales'].std():.1f}")


# tab 2 - inventory
with tab2:
    st.subheader(f"Inventory Decisions: {selected_item} @ {selected_store}")

    inv_results = load_results("inventory_simulation.csv")
    if inv_results is not None:
        item_inv = inv_results[
            (inv_results["item_id"] == selected_item) &
            (inv_results["store_id"] == selected_store)
        ]
        if len(item_inv) > 0:
            for _, row in item_inv.iterrows():
                policy = row["policy"]
                with st.expander(f"Policy: ({policy})", expanded=True):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Service Level", f"{row['service_level']:.1%}")
                    c2.metric("Stockout Rate", f"{row['stockout_rate']:.1%}")
                    c3.metric("Total Cost", f"${row['total_cost']:,.0f}")
                    c4.metric("Orders Placed", f"{row['orders_placed']:.0f}")
        else:
            st.info("No results for this item. Run: python agents/planner.py --simulate")
    else:
        st.info("Run planner first: python agents/planner.py --simulate")

    log = load_pipeline_log(selected_item, selected_store)
    if log and "plans" in log:
        st.subheader("Latest Plan")
        for plan in log["plans"]:
            st.json(plan)


# tab 3 - agent trace
with tab3:
    st.subheader(f"Agent Log: {selected_item} @ {selected_store}")

    log = load_pipeline_log(selected_item, selected_store)
    if log:
        st.markdown(f"**Revisions:** {log.get('revision_count', 0)}")

        # color code each agent's messages
        for i, entry in enumerate(log.get("log", [])):
            if "[Forecaster]" in entry:
                st.markdown(f"🔵 {entry}")
            elif "[Uncertainty]" in entry:
                st.markdown(f"🟣 {entry}")
            elif "[Planner]" in entry:
                st.markdown(f"🟢 {entry}")
            elif "[Critic]" in entry:
                st.markdown(f"🟠 {entry}")
            elif "[Router]" in entry:
                st.markdown(f"⚪ {entry}")
            elif "[Summary]" in entry:
                st.markdown(f"🟡 {entry}")
            else:
                st.markdown(f"  {entry}")

        if log.get("summary"):
            st.divider()
            st.subheader("Final Summary")
            st.write(log["summary"])
    else:
        st.info("No agent trace yet. Run: python agents/orchestrator.py --run")


# tab 4 - shock simulator
with tab4:
    st.subheader("Demand Shock Simulator")

    shock_type = st.selectbox(
        "Shock Type",
        ["None", "Demand Spike (2x)", "Demand Drop (50%)", "Zero Demand (3 days)"]
    )
    shock_magnitude = st.slider("Magnitude", 0.0, 3.0, 2.0, 0.1)

    item_data = df[
        (df["item_id"] == selected_item) &
        (df["store_id"] == selected_store) &
        (df["split"] == "val")
    ].sort_values("date")

    if len(item_data) > 0:
        original = item_data["sales"].values.copy()
        shocked = original.copy()

        # apply the shock in the middle of the validation period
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
            mode="lines", name="Original",
            line=dict(color="#2196F3"),
        ))
        fig.add_trace(go.Scatter(
            x=item_data["date"], y=shocked,
            mode="lines", name="With Shock",
            line=dict(color="#F44336", width=2),
        ))
        fig.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        c1.metric("Original Avg", f"{original.mean():.1f}")
        c2.metric("Shocked Avg", f"{shocked.mean():.1f}",
                   delta=f"{shocked.mean() - original.mean():.1f}")


# tab 5 - evaluation results
with tab5:
    st.subheader("Model Evaluation")

    fc_comp = load_results("forecast_comparison.csv")
    if fc_comp is not None:
        st.markdown("**Forecast Model Comparison (Val Set)**")
        st.dataframe(fc_comp, use_container_width=True)

    cal = load_results("calibration.csv")
    if cal is not None:
        st.markdown("**Uncertainty Calibration**")
        st.dataframe(cal, use_container_width=True)

    inv = load_results("inventory_simulation.csv")
    if inv is not None:
        st.markdown("**Inventory Policy Comparison**")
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
        )
        st.plotly_chart(fig, use_container_width=True)

    shocks = load_results("shock_detection.csv")
    if shocks is not None:
        st.markdown("**Detected Demand Shocks**")
        shock_summary = shocks["type"].value_counts().reset_index()
        shock_summary.columns = ["Shock Type", "Count"]
        st.dataframe(shock_summary, use_container_width=True)

    if fc_comp is None and cal is None and inv is None:
        st.info(
            "No evaluation results yet. Run the full pipeline first.\n\n"
            "See main.py --help for steps."
        )


# footer
st.divider()
st.caption("Agentic Demand Forecasting | Capstone Project 2026")
