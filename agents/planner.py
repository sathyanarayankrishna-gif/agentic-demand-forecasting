"""
planner agent - converts forecasts into inventory decisions
implements two policies: (s,Q) fixed quantity and (s,S) order-up-to
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    FORECAST_HORIZON, LEAD_TIME_DAYS, SERVICE_LEVEL,
    HOLDING_COST_PER_UNIT, STOCKOUT_COST_PER_UNIT,
    DATA_FEATURES, RESULTS_DIR, CONFIDENCE_THRESHOLD,
)
from config.schemas import UncertaintyRecord, PlannerRecord


# --- safety stock calculation ---

def compute_safety_stock(
    demand_std: float,
    lead_time: int,
    service_level: float,
    confidence_score: float = 1.0,
) -> float:
    # safety stock = z * std * sqrt(lead_time)
    # if confidence is low we add extra buffer (up to 50% more)
    z = stats.norm.ppf(service_level)  # 1.645 for 95%

    buffer_factor = 1 + 0.5 * (1 - confidence_score)

    safety_stock = z * demand_std * np.sqrt(lead_time) * buffer_factor
    return max(0, round(safety_stock, 1))


# --- (s, Q) policy: fixed reorder quantity ---

def policy_sQ(
    forecast_mean: float,
    demand_std: float,
    lead_time: int,
    service_level: float,
    current_inventory: float,
    confidence_score: float,
) -> dict:
    # s = reorder point = demand_during_lead_time + safety_stock
    # Q = simplified EOQ
    # when inventory <= s, order exactly Q units
    ss = compute_safety_stock(demand_std, lead_time, service_level, confidence_score)
    demand_during_lt = forecast_mean * lead_time
    reorder_point = demand_during_lt + ss

    # simplified EOQ formula
    ordering_cost = 50  # assumed fixed cost per order
    monthly_demand = max(forecast_mean * 28, 1)
    Q = np.sqrt(2 * monthly_demand * ordering_cost / max(HOLDING_COST_PER_UNIT, 0.01))
    Q = max(round(Q), 1)

    should_order = current_inventory <= reorder_point

    return {
        "reorder_point": round(reorder_point, 1),
        "order_quantity": Q if should_order else 0,
        "safety_stock": ss,
        "should_order": should_order,
        "policy_used": "sQ",
    }


# --- (s, S) policy: order-up-to ---

def policy_sS(
    forecast_mean: float,
    demand_std: float,
    lead_time: int,
    service_level: float,
    current_inventory: float,
    confidence_score: float,
    review_period: int = 7,  # weekly review
) -> dict:
    # s = reorder point (same as sQ)
    # S = order-up-to level = demand over (LT + review) + safety stock
    # when inventory <= s, order (S - current) units
    ss = compute_safety_stock(demand_std, lead_time, service_level, confidence_score)
    demand_during_lt = forecast_mean * lead_time
    reorder_point = demand_during_lt + ss

    S = forecast_mean * (lead_time + review_period) + ss
    S = round(S, 1)

    should_order = current_inventory <= reorder_point
    order_qty = max(0, S - current_inventory) if should_order else 0

    return {
        "reorder_point": round(reorder_point, 1),
        "order_quantity": round(order_qty, 1),
        "safety_stock": ss,
        "should_order": should_order,
        "policy_used": "sS",
    }


# --- planner agent class ---

class PlannerAgent:
    """Takes forecasts + uncertainty -> inventory decisions."""

    def recommend(
        self,
        uncertainties: list[UncertaintyRecord],
        current_inventory: float = 100,
    ) -> list[PlannerRecord]:
        """Run both policies and pick the better one based on confidence."""
        if not uncertainties:
            return []

        item_id = uncertainties[0].item_id
        store_id = uncertainties[0].store_id

        # get demand stats from forecasts
        point_forecasts = [u.point_forecast for u in uncertainties]
        forecast_mean = np.mean(point_forecasts)
        forecast_std = np.std(point_forecasts) if len(point_forecasts) > 1 else forecast_mean * 0.3

        avg_confidence = np.mean([u.confidence_score for u in uncertainties])

        # run both policies
        sq_result = policy_sQ(
            forecast_mean, forecast_std, LEAD_TIME_DAYS,
            SERVICE_LEVEL, current_inventory, avg_confidence,
        )
        ss_result = policy_sS(
            forecast_mean, forecast_std, LEAD_TIME_DAYS,
            SERVICE_LEVEL, current_inventory, avg_confidence,
        )

        # pick policy: sS is more adaptive so use it when confidence is low
        # sQ is simpler and cheaper when we're confident
        if avg_confidence >= CONFIDENCE_THRESHOLD:
            chosen = sq_result
            reasoning = (
                f"Using (s,Q) policy: confidence is high ({avg_confidence:.2f}). "
                f"Average daily demand forecast: {forecast_mean:.1f} units. "
                f"Safety stock: {chosen['safety_stock']} units at {SERVICE_LEVEL:.0%} service level. "
                f"{'ORDER NOW: inventory below reorder point.' if chosen['should_order'] else 'No order needed: inventory above reorder point.'}"
            )
        else:
            chosen = ss_result
            reasoning = (
                f"Using (s,S) policy: confidence is LOW ({avg_confidence:.2f}), "
                f"so using the more adaptive order-up-to policy. "
                f"Average daily demand forecast: {forecast_mean:.1f} units. "
                f"Safety stock INCREASED to {chosen['safety_stock']} units (buffer for uncertainty). "
                f"{'ORDER NOW: inventory below reorder point.' if chosen['should_order'] else 'No order needed.'}"
            )

        record = PlannerRecord(
            item_id=item_id,
            store_id=store_id,
            current_inventory=current_inventory,
            reorder_point=chosen["reorder_point"],
            order_quantity=chosen["order_quantity"],
            safety_stock=chosen["safety_stock"],
            policy_used=chosen["policy_used"],
            should_order=chosen["should_order"],
            reasoning=reasoning,
        )

        return [record]


# --- inventory simulation ---
# simulates day-by-day inventory to compute KPIs like stockout rate

def simulate_inventory(
    actual_demand: np.ndarray,
    forecast_mean: float,
    forecast_std: float,
    initial_inventory: float = 100,
    policy: str = "sQ",
    confidence: float = 0.8,
) -> dict:
    if policy == "sQ":
        params = policy_sQ(
            forecast_mean, forecast_std, LEAD_TIME_DAYS,
            SERVICE_LEVEL, initial_inventory, confidence,
        )
    else:
        params = policy_sS(
            forecast_mean, forecast_std, LEAD_TIME_DAYS,
            SERVICE_LEVEL, initial_inventory, confidence,
        )

    reorder_point = params["reorder_point"]
    order_qty = params["order_quantity"]

    inventory = initial_inventory
    stockouts = 0
    total_holding = 0
    total_stockout = 0
    orders_placed = 0
    pending_orders = []  # (arrival_day, quantity)

    for day, demand in enumerate(actual_demand):
        # receive arriving orders
        arriving = [q for d, q in pending_orders if d == day]
        inventory += sum(arriving)
        pending_orders = [(d, q) for d, q in pending_orders if d != day]

        # fulfill demand
        fulfilled = min(inventory, demand)
        unfulfilled = demand - fulfilled
        inventory -= fulfilled

        # track costs
        if unfulfilled > 0:
            stockouts += 1
            total_stockout += unfulfilled * STOCKOUT_COST_PER_UNIT
        total_holding += max(inventory, 0) * HOLDING_COST_PER_UNIT

        # check if we need to reorder
        if inventory <= reorder_point and not any(True for d, q in pending_orders):
            if policy == "sQ":
                qty = max(order_qty, 1)
            else:
                target_S = forecast_mean * (LEAD_TIME_DAYS + 7) + params["safety_stock"]
                qty = max(0, target_S - inventory)

            if qty > 0:
                pending_orders.append((day + LEAD_TIME_DAYS, qty))
                orders_placed += 1

    n_days = len(actual_demand)
    return {
        "stockout_rate": stockouts / max(n_days, 1),
        "service_level": 1 - stockouts / max(n_days, 1),
        "total_holding_cost": round(total_holding, 2),
        "total_stockout_cost": round(total_stockout, 2),
        "total_cost": round(total_holding + total_stockout, 2),
        "avg_inventory": round(inventory, 1),
        "orders_placed": orders_placed,
    }


def run_simulation():
    """Run inventory sim on test data, compare sQ vs sS."""
    print("=" * 55)
    print("  PLANNER AGENT - Inventory Simulation")
    print("=" * 55)

    import pyarrow.parquet as pq
    import gc as _gc
    _keep = ["item_id","store_id","date","sales","split"]
    _chunks = []
    for _batch in pq.ParquetFile(DATA_FEATURES / "m5_features.parquet").iter_batches(batch_size=500_000, columns=_keep):
        _chunks.append(_batch.to_pandas())
    df = pd.concat(_chunks, ignore_index=True)
    del _chunks; _gc.collect()
    print(f"  Loaded {len(df):,} rows")
    df["date"] = pd.to_datetime(df["date"])

    # use test set, fall back to val if test is too small
    test = df[df["split"] == "test"].copy()
    if len(test) < 10:
        print("  Test set too small, using validation set instead...")
        test = df[df["split"] == "val"].copy()
    results = []

    combos = test.groupby(["item_id", "store_id"]).size().nlargest(10).index.tolist()

    for item_id, store_id in combos:
        mask = (test["item_id"] == item_id) & (test["store_id"] == store_id)
        actual = test.loc[mask, "sales"].values

        if len(actual) < 7:
            continue

        fmean = actual.mean()
        fstd = actual.std()

        for pol in ["sQ", "sS"]:
            sim = simulate_inventory(actual, fmean, fstd, policy=pol)
            sim["item_id"] = item_id
            sim["store_id"] = store_id
            sim["policy"] = pol
            results.append(sim)

    results_df = pd.DataFrame(results)
    if results_df.empty:
        print("  No simulation results generated. Check data splits.")
        return
    results_df.to_csv(RESULTS_DIR / "inventory_simulation.csv", index=False)

    summary = results_df.groupby("policy").agg({
        "service_level": "mean",
        "stockout_rate": "mean",
        "total_cost": "mean",
    }).round(4)

    print("\n" + "=" * 50)
    print("SIMULATION RESULTS (Policy Comparison)")
    print("=" * 50)
    print(summary.to_string())
    print(f"\n  Results saved: {RESULTS_DIR / 'inventory_simulation.csv'}")
    print(f"\nNext step: python agents/critic.py --review")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--simulate":
        run_simulation()
    else:
        print("Usage: python agents/planner.py --simulate")
