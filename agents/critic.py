"""
critic agent - reviews other agents outputs and detects demand shocks
basically the quality control step before we finalize anything
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATA_FEATURES, RESULTS_DIR, MAX_CRITIC_REVISIONS,
)
from config.schemas import (
    ForecastRecord, UncertaintyRecord, PlannerRecord, CriticRecord,
)


# --- shock detection ---
# looks for unusual demand patterns using 3 different methods

def detect_shocks(df: pd.DataFrame, item_id: str, store_id: str) -> list[dict]:
    """Find demand shocks: statistical outliers, calendar events, weather extremes."""
    mask = (df["item_id"] == item_id) & (df["store_id"] == store_id)
    subset = df[mask].sort_values("date").copy()

    if len(subset) < 28:
        return []

    shocks = []

    # 1. statistical: sales > 2 std from 28-day rolling mean
    if "rolling_mean_28" in subset.columns and "rolling_std_28" in subset.columns:
        upper = subset["rolling_mean_28"] + 2 * subset["rolling_std_28"]
        lower = subset["rolling_mean_28"] - 2 * subset["rolling_std_28"]

        stat_shock = (subset["sales"] > upper) | (subset["sales"] < lower.clip(lower=0))
        shock_dates = subset.loc[stat_shock, "date"].tolist()
        for d in shock_dates:
            shocks.append({
                "date": d,
                "type": "trend_break",
                "description": f"Sales deviated >2 std from 28-day mean on {d.date()}",
            })

    # 2. calendar events (holidays, snap days)
    if "has_event" in subset.columns:
        event_rows = subset[subset["has_event"] == 1]
        for _, row in event_rows.iterrows():
            shocks.append({
                "date": row["date"],
                "type": "holiday",
                "description": f"Calendar event detected on {row['date'].date()}",
            })

    if "is_snap" in subset.columns:
        snap_rows = subset[subset["is_snap"] == 1]
        # only flag snap days where there's actually a spike
        for _, row in snap_rows.iterrows():
            if "rolling_mean_7" in subset.columns:
                if row["sales"] > row.get("rolling_mean_7", 0) * 1.5:
                    shocks.append({
                        "date": row["date"],
                        "type": "holiday",
                        "description": f"SNAP day with sales spike on {row['date'].date()}",
                    })

    # 3. extreme weather
    if "temp_deviation" in subset.columns:
        extreme_weather = subset[subset["temp_deviation"].abs() > 10]
        for _, row in extreme_weather.iterrows():
            shocks.append({
                "date": row["date"],
                "type": "weather",
                "description": f"Extreme temp deviation ({row['temp_deviation']:.1f}C) on {row['date'].date()}",
            })

    return shocks


# --- critic agent class ---

class CriticAgent:
    """Reviews forecasts and plans, flags problems, requests revisions if needed."""

    def __init__(self):
        path = DATA_FEATURES / "m5_features.parquet"
        if path.exists():
            import pyarrow.parquet as pq
            import gc as _gc
            _items = pq.read_table(path, columns=["item_id"]).to_pandas()
            _unique = _items["item_id"].unique()
            del _items; _gc.collect()
            import numpy as _np
            _np.random.seed(42)
            _pick = set(_np.random.choice(_unique, size=max(1, len(_unique)//10), replace=False))
            del _unique; _gc.collect()
            _keep = ["item_id","store_id","date","sales","split","has_event","is_snap",
                      "sell_price","rolling_mean_7","rolling_mean_28","rolling_std_28","temp_deviation"]
            _valid = [c for c in _keep if c in pq.read_schema(path).names]
            _chunks = []
            for _b in pq.ParquetFile(path).iter_batches(batch_size=500_000, columns=_valid):
                _c = _b.to_pandas()
                _c = _c[_c["item_id"].isin(_pick)]
                if len(_c): _chunks.append(_c)
            self.df = pd.concat(_chunks, ignore_index=True)
            del _chunks; _gc.collect()
            self.df["date"] = pd.to_datetime(self.df["date"])
        else:
            self.df = pd.DataFrame()

    def review(
        self,
        forecasts: list[ForecastRecord],
        uncertainties: list[UncertaintyRecord],
        plans: list[PlannerRecord],
    ) -> list[CriticRecord]:
        """
        Check everything makes sense:
        1. forecasts within reasonable range?
        2. prediction intervals valid?
        3. inventory plan accounts for shocks?
        4. any obvious errors?
        """
        if not forecasts:
            return []

        item_id = forecasts[0].item_id
        store_id = forecasts[0].store_id

        # get historical stats for comparison
        mask = (
            (self.df["item_id"] == item_id) &
            (self.df["store_id"] == store_id) &
            (self.df["split"] == "train")
        )
        history = self.df.loc[mask, "sales"]
        hist_mean = history.mean() if len(history) > 0 else 0
        hist_std = history.std() if len(history) > 0 else 1
        hist_max = history.max() if len(history) > 0 else 100

        # check for recent shocks
        shocks = detect_shocks(self.df, item_id, store_id)
        recent_shocks = [s for s in shocks if hasattr(s["date"], "date")]

        reviews = []
        for fc in forecasts:
            shock_detected = False
            shock_type = None
            forecast_ok = True
            plan_ok = True
            recommendation = "accept"
            reasons = []

            # check 1: is the forecast reasonable?
            if fc.predicted_sales < 0:
                forecast_ok = False
                reasons.append("Negative forecast detected")
                recommendation = "revise_forecast"

            elif fc.predicted_sales > hist_max * 3:
                forecast_ok = False
                reasons.append(
                    f"Forecast ({fc.predicted_sales:.0f}) is >3x historical max ({hist_max:.0f})"
                )
                recommendation = "revise_forecast"

            elif abs(fc.predicted_sales - hist_mean) > 3 * hist_std:
                reasons.append(
                    f"Forecast deviates >3 std from historical mean "
                    f"({fc.predicted_sales:.1f} vs mean {hist_mean:.1f})"
                )
                forecast_ok = True  # might be legit trend change

            # check 2: any upcoming shocks?
            for shock in recent_shocks[-5:]:
                shock_detected = True
                shock_type = shock["type"]

            # check 3: uncertainty intervals make sense?
            matching_unc = [u for u in uncertainties if u.date == fc.date]
            if matching_unc:
                u = matching_unc[0]
                interval_width = u.upper_95 - u.lower_95
                if interval_width <= 0:
                    reasons.append("Invalid prediction interval (width <= 0)")
                    recommendation = "revise_forecast"
                elif u.confidence_score < 0.3:
                    reasons.append(
                        f"Very low confidence ({u.confidence_score:.2f}). "
                        "Forecast may be unreliable."
                    )

            # check 4: does the plan make sense?
            if plans:
                plan = plans[0]
                if plan.safety_stock <= 0 and shock_detected:
                    plan_ok = False
                    recommendation = "revise_plan"
                    reasons.append(
                        "Zero safety stock during a shock period - increase buffer"
                    )
                if plan.order_quantity > hist_max * FORECAST_HORIZON:
                    plan_ok = False
                    reasons.append(
                        f"Order quantity ({plan.order_quantity:.0f}) seems excessive"
                    )
                    recommendation = "revise_plan"

            reasoning = "; ".join(reasons) if reasons else "All checks passed."

            reviews.append(CriticRecord(
                item_id=item_id,
                store_id=store_id,
                date=fc.date,
                shock_detected=shock_detected,
                shock_type=shock_type,
                forecast_acceptable=forecast_ok,
                plan_acceptable=plan_ok,
                recommendation=recommendation,
                reasoning=reasoning,
            ))

        return reviews


# --- evaluation / shock detection across all items ---

from agents.forecaster import ForecasterAgent, load_features, FEATURE_COLS, FORECAST_HORIZON

def run_full_evaluation():
    """Run shock detection across top item-store combos."""
    print("=" * 55)
    print("  CRITIC AGENT - Review & Evaluation")
    print("=" * 55)

    df = load_features()

    all_shocks = []
    combos = df.groupby(["item_id", "store_id"]).size().nlargest(20).index.tolist()

    print("\nDetecting demand shocks...")
    for item_id, store_id in combos:
        shocks = detect_shocks(df, item_id, store_id)
        for s in shocks:
            s["item_id"] = item_id
            s["store_id"] = store_id
            all_shocks.append(s)

    shock_df = pd.DataFrame(all_shocks)
    if not shock_df.empty:
        shock_summary = shock_df["type"].value_counts()
        print(f"\nShock Summary:")
        for stype, count in shock_summary.items():
            print(f"  {stype}: {count} events")
        shock_df.to_csv(RESULTS_DIR / "shock_detection.csv", index=False)
        print(f"  Saved to {RESULTS_DIR / 'shock_detection.csv'}")
    else:
        print("  No shocks detected (check data availability)")

    print(f"\nNext step: python agents/orchestrator.py --run")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--review":
        run_full_evaluation()
    else:
        print("Usage: python agents/critic.py --review")
