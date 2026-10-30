# orchestrator.py - connects all 4 agents using LangGraph
# flow: Forecaster -> Uncertainty -> Planner -> Critic
#       if critic rejects -> loops back to forecaster (max 2 times)
#       if accepted -> generates summary with LLM
import sys
import json
import warnings
from pathlib import Path
from datetime import date
from typing import TypedDict, Annotated

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    GROQ_API_KEY, GROQ_MODEL, FORECAST_HORIZON,
    MAX_CRITIC_REVISIONS, RESULTS_DIR, LOGS_DIR,
    PILOT_STORES, DATA_FEATURES,
    LLM_BACKEND, OLLAMA_MODEL, OLLAMA_BASE_URL,
)
from config.schemas import (
    ForecastRecord, UncertaintyRecord, PlannerRecord, CriticRecord,
)
from agents.forecaster import ForecasterAgent
from agents.uncertainty import UncertaintyAgent
from agents.planner import PlannerAgent
from agents.critic import CriticAgent


# langgraph state - basically a dict that gets passed between nodes
class PipelineState(TypedDict):
    item_id: str
    store_id: str
    horizon: int
    forecasts: list
    uncertainties: list
    plans: list
    reviews: list
    revision_count: int
    final_summary: str
    log: list  # trace of agent actions


# global agent instances so we dont reload models every time
_forecaster = None
_uncertainty = None
_planner = None
_critic = None

def _get_agents():
    global _forecaster, _uncertainty, _planner, _critic
    if _forecaster is None:
        print("  Initializing agents...")
        _forecaster = ForecasterAgent()
        _uncertainty = UncertaintyAgent()
        _planner = PlannerAgent()
        _critic = CriticAgent()
    return _forecaster, _uncertainty, _planner, _critic


# --- agent node functions ---
# each one takes the state dict, does its thing, and returns it

def forecaster_node(state: PipelineState) -> PipelineState:
    forecaster, _, _, _ = _get_agents()

    log_entry = f"[Forecaster] Generating {state['horizon']}-day forecast for {state['item_id']} @ {state['store_id']}"
    print(f"  {log_entry}")

    forecasts = forecaster.predict(
        state["item_id"], state["store_id"], state["horizon"]
    )

    state["forecasts"] = forecasts
    state["log"] = state.get("log", []) + [log_entry]
    return state


def uncertainty_node(state: PipelineState) -> PipelineState:
    # adds prediction intervals to the forecasts
    _, uncertainty, _, _ = _get_agents()

    log_entry = f"[Uncertainty] Computing prediction intervals and confidence scores"
    print(f"  {log_entry}")

    uncertainties = uncertainty.evaluate(state["forecasts"])

    state["uncertainties"] = uncertainties
    state["log"] = state.get("log", []) + [log_entry]

    if uncertainties:
        avg_conf = sum(u.confidence_score for u in uncertainties) / len(uncertainties)
        state["log"].append(f"[Uncertainty] Average confidence: {avg_conf:.2f}")
        # print(f"  DEBUG avg confidence = {avg_conf}")

    return state


def planner_node(state: PipelineState) -> PipelineState:
    # takes uncertainty results and figures out inventory decisions
    _, _, planner, _ = _get_agents()

    log_entry = f"[Planner] Computing inventory decisions"
    print(f"  {log_entry}")

    plans = planner.recommend(state["uncertainties"])

    state["plans"] = plans
    state["log"] = state.get("log", []) + [log_entry]

    if plans:
        p = plans[0]
        state["log"].append(
            f"[Planner] Policy: {p.policy_used} | "
            f"Order: {p.order_quantity} units | "
            f"Safety stock: {p.safety_stock}"
        )

    return state


def critic_node(state: PipelineState) -> PipelineState:
    # reviews everything and decides if we need to redo
    _, _, _, critic = _get_agents()

    log_entry = f"[Critic] Reviewing forecasts and plans (revision #{state.get('revision_count', 0)})"
    print(f"  {log_entry}")

    reviews = critic.review(
        state["forecasts"],
        state["uncertainties"],
        state["plans"],
    )

    state["reviews"] = reviews
    state["log"] = state.get("log", []) + [log_entry]

    # check if any review says we need to revise
    needs_revision = any(
        r.recommendation in ("revise_forecast", "revise_plan")
        for r in reviews
    )

    if needs_revision:
        reasons = [r.reasoning for r in reviews if r.recommendation != "accept"]
        state["log"].append(f"[Critic] Revision requested: {'; '.join(reasons[:3])}")
    else:
        state["log"].append("[Critic] All checks passed ✓")

    return state


def should_revise(state: PipelineState) -> str:
    """conditional edge - decides whether to loop back or move on"""
    revision_count = state.get("revision_count", 0)

    if revision_count >= MAX_CRITIC_REVISIONS:
        print(f"  [Router] Max revisions reached ({MAX_CRITIC_REVISIONS}). Accepting as-is.")
        return "accept"

    needs_revision = any(
        r.recommendation in ("revise_forecast", "revise_plan")
        for r in state.get("reviews", [])
    )

    if needs_revision:
        state["revision_count"] = revision_count + 1
        print(f"  [Router] Revision needed → back to Forecaster (attempt {state['revision_count']})")
        return "revise"
    else:
        print("  [Router] All checks passed → Final summary")
        return "accept"


def summary_node(state: PipelineState) -> PipelineState:
    """last node - generates a text summary using the LLM"""
    log_entry = "[Summary] Generating final decision summary"
    print(f"  {log_entry}")

    fc = state["forecasts"]
    unc = state["uncertainties"]
    plans = state["plans"]
    reviews = state["reviews"]

    # calc some summary stats
    if fc:
        avg_forecast = sum(f.predicted_sales for f in fc) / len(fc)
        model_used = fc[0].model_used
    else:
        avg_forecast = 0
        model_used = "unknown"

    if unc:
        avg_confidence = sum(u.confidence_score for u in unc) / len(unc)
    else:
        avg_confidence = 0

    shocks = [r for r in reviews if r.shock_detected]

    # try to get LLM to write a nice summary
    summary = _generate_llm_summary(state)

    if not summary:
        # fallback if LLM is not available
        summary = (
            f"FORECAST SUMMARY for {state['item_id']} @ {state['store_id']}:\n"
            f"- Model: {model_used}\n"
            f"- Average daily forecast: {avg_forecast:.1f} units\n"
            f"- Confidence: {avg_confidence:.2f}\n"
            f"- Shocks detected: {len(shocks)}\n"
        )
        if plans:
            p = plans[0]
            summary += (
                f"- Policy: {p.policy_used}\n"
                f"- Should order: {'YES' if p.should_order else 'NO'}\n"
                f"- Order quantity: {p.order_quantity} units\n"
                f"- Safety stock: {p.safety_stock} units\n"
            )

    state["final_summary"] = summary
    state["log"] = state.get("log", []) + [log_entry]
    return state


def _generate_llm_summary(state: PipelineState) -> str:
    """calls the LLM (groq or ollama) to generate a summary"""

    fc = state["forecasts"]
    plans = state["plans"]

    # build the prompt
    context = f"""
You are an inventory management AI assistant. Summarize these results in 3-4 sentences:

Item: {state['item_id']} at Store: {state['store_id']}
Forecast horizon: {state['horizon']} days
Model used: {fc[0].model_used if fc else 'unknown'}
Average daily forecast: {sum(f.predicted_sales for f in fc) / max(len(fc), 1):.1f} units
Confidence: {sum(u.confidence_score for u in state.get('uncertainties', [])) / max(len(state.get('uncertainties', [])), 1):.2f}
"""
    if plans:
        p = plans[0]
        context += f"""
Policy: {p.policy_used}
Should order: {'Yes' if p.should_order else 'No'}
Order quantity: {p.order_quantity} units
Safety stock: {p.safety_stock} units
Reasoning: {p.reasoning}
"""
    context += "\nProvide a clear, actionable summary for the store manager."

    # pick which backend to use
    if LLM_BACKEND == "ollama":
        return _call_ollama(context)
    else:
        return _call_groq(context)


def _call_groq(context: str) -> str:
    if not GROQ_API_KEY:
        return ""
    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0.3)
        response = llm.invoke(context)
        return response.content
    except Exception as e:
        print(f"  [LLM] Groq API call failed: {e}")
        return ""


def _call_ollama(context: str) -> str:
    # uses local ollama - no api key needed which is nice
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )
        response = llm.invoke(context)
        return response.content
    except Exception as e:
        print(f"  [LLM] Ollama call failed: {e}")
        return ""


# --- building the langgraph ---

def build_graph():
    """this is the main graph that connects all the agents together"""
    from langgraph.graph import StateGraph, END

    graph = StateGraph(PipelineState)

    # add all agent nodes
    graph.add_node("forecaster", forecaster_node)
    graph.add_node("uncertainty", uncertainty_node)
    graph.add_node("planner", planner_node)
    graph.add_node("critic", critic_node)
    graph.add_node("summary", summary_node)

    # linear flow: forecaster -> uncertainty -> planner -> critic
    graph.add_edge("forecaster", "uncertainty")
    graph.add_edge("uncertainty", "planner")
    graph.add_edge("planner", "critic")

    # after critic we either loop back or finish
    graph.add_conditional_edges(
        "critic",
        should_revise,
        {
            "revise": "forecaster",   # loop back
            "accept": "summary",      # finish
        },
    )

    graph.add_edge("summary", END)
    graph.set_entry_point("forecaster")

    return graph.compile()


# --- running the pipeline ---

def run_pipeline(item_id: str, store_id: str, horizon: int = FORECAST_HORIZON):
    """runs the full pipeline for one item-store combo"""
    print(f"\n{'=' * 60}")
    print(f"  RUNNING PIPELINE: {item_id} @ {store_id} ({horizon} days)")
    print(f"{'=' * 60}")

    graph = build_graph()

    initial_state: PipelineState = {
        "item_id": item_id,
        "store_id": store_id,
        "horizon": horizon,
        "forecasts": [],
        "uncertainties": [],
        "plans": [],
        "reviews": [],
        "revision_count": 0,
        "final_summary": "",
        "log": [],
    }

    result = graph.invoke(initial_state)

    # save the log so we can look at it later
    log_file = LOGS_DIR / f"pipeline_{item_id}_{store_id}.json"
    with open(log_file, "w") as f:
        log_data = {
            "item_id": item_id,
            "store_id": store_id,
            "horizon": horizon,
            "revision_count": result["revision_count"],
            "summary": result["final_summary"],
            "log": result["log"],
            "forecasts": [fc.model_dump() for fc in result["forecasts"]],
            "plans": [p.model_dump() for p in result["plans"]],
        }
        json.dump(log_data, f, indent=2, default=str)

    print(f"\n{'-' * 60}")
    print("FINAL SUMMARY:")
    print(f"{'-' * 60}")
    print(result["final_summary"])
    print(f"\n  Pipeline log saved: {log_file}")

    return result


def run_batch():
    """run pipeline for the top item-store combos"""
    print("=" * 60)
    print("  MULTI-AGENT ORCHESTRATOR - Batch Run")
    print("=" * 60)

    import pandas as pd

    import pyarrow.parquet as pq
    _chunks = []
    for _b in pq.ParquetFile(DATA_FEATURES / "m5_features.parquet").iter_batches(
        batch_size=500_000, columns=["item_id","store_id","sales"]
    ):
        _chunks.append(_b.to_pandas())
    df = pd.concat(_chunks, ignore_index=True)
    del _chunks
    # get top 3 item-store combos by total sales
    combos = (
        df.groupby(["item_id", "store_id"])["sales"]
        .sum()
        .nlargest(3)
        .index.tolist()
    )

    all_results = []
    for item_id, store_id in combos:
        try:
            result = run_pipeline(item_id, store_id)
            all_results.append({
                "item_id": item_id,
                "store_id": store_id,
                "revisions": result["revision_count"],
                "summary": result["final_summary"][:200],
            })
        except Exception as e:
            print(f"  Failed for {item_id} @ {store_id}: {e}")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(RESULTS_DIR / "pipeline_results.csv", index=False)
    print(f"\n  Batch results saved: {RESULTS_DIR / 'pipeline_results.csv'}")
    print(f"\nNext step: streamlit run app/dashboard.py")


# TODO: make the query parser smarter with the LLM instead of keyword matching
def parse_query(query: str) -> tuple:
    """parse a natural language query into item_id, store_id, horizon
    pretty basic right now, just looks for keywords"""
    words = query.lower().split()

    item_id = None
    store_id = None
    horizon = FORECAST_HORIZON

    for w in words:
        w_upper = w.upper()
        if w_upper in PILOT_STORES:
            store_id = w_upper
        elif "FOODS" in w_upper or "HOBBIES" in w_upper or "HOUSEHOLD" in w_upper:
            item_id = w_upper

    # look for numbers (horizon)
    import re
    numbers = re.findall(r"\d+", query)
    if numbers:
        horizon = int(numbers[-1])
        if horizon > 365:
            horizon = FORECAST_HORIZON

    return item_id, store_id, horizon


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--run":
        run_batch()
    elif len(sys.argv) > 2 and sys.argv[1] == "--query":
        query = " ".join(sys.argv[2:])
        item_id, store_id, horizon = parse_query(query)
        if item_id and store_id:
            run_pipeline(item_id, store_id, horizon)
        else:
            print("Could not parse query. Use:")
            print('  python agents/orchestrator.py --query "FOODS_3_090 CA_1 28"')
    else:
        print("Usage:")
        print("  python agents/orchestrator.py --run")
        print('  python agents/orchestrator.py --query "FOODS_3_090 CA_1 28"')
