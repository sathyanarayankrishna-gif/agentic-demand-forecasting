"""
evaluate all the models and compute metrics for the report
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATA_FEATURES, MODELS_DIR, RESULTS_DIR,
)
from agents.forecaster import FEATURE_COLS


# --- metrics ---

def wape(y_true, y_pred):
    # weighted absolute percentage error
    # better than MAPE because it doesnt blow up when actuals are 0
    return np.sum(np.abs(y_true - y_pred)) / max(np.sum(np.abs(y_true)), 1)

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def evaluate_forecasts():
    """run evaluation on val and test sets for all models"""
    print("=" * 50)
    print("  EVALUATION - All Models")
    print("=" * 50)

    import pyarrow.parquet as pq
    import gc as _gc
    # Sample 10% of items for evaluation
    _items = pq.read_table(DATA_FEATURES / "m5_features.parquet", columns=["item_id"]).to_pandas()
    _unique = _items["item_id"].unique()
    del _items; _gc.collect()
    np.random.seed(42)
    _pick = set(np.random.choice(_unique, size=max(1, len(_unique)//10), replace=False))
    del _unique; _gc.collect()
    _keep = ["item_id","store_id","date","sales","split"] + FEATURE_COLS
    _chunks = []
    for _b in pq.ParquetFile(DATA_FEATURES / "m5_features.parquet").iter_batches(
        batch_size=500_000, columns=_keep
    ):
        _c = _b.to_pandas()
        _c = _c[_c["item_id"].isin(_pick)]
        if len(_c): _chunks.append(_c)
    df = pd.concat(_chunks, ignore_index=True)
    del _chunks; _gc.collect()
    print(f"  Loaded {len(df):,} rows (10% sample)")
    df["date"] = pd.to_datetime(df["date"])

    available_cols = [c for c in FEATURE_COLS if c in df.columns]

    results = {}

    # val set
    val = df[df["split"] == "val"].dropna(subset=["lag_1", "lag_7"]).copy()
    X_val = val[available_cols].fillna(0)
    y_val = val["sales"].values

    # test set
    test = df[df["split"] == "test"].dropna(subset=["lag_1", "lag_7"]).copy()
    X_test = test[available_cols].fillna(0)
    y_test = test["sales"].values

    # evaluate each trained model
    for model_name in ["xgboost", "lightgbm"]:
        model_path = MODELS_DIR / f"{model_name}_forecaster.joblib"
        if not model_path.exists():
            print(f"  {model_name} not found, skipping")
            continue

        model = joblib.load(model_path)

        # val metrics
        val_preds = np.maximum(0, model.predict(X_val))
        val_metrics = {
            "val_wape": round(wape(y_val, val_preds), 4),
            "val_rmse": round(rmse(y_val, val_preds), 4),
            "val_mae": round(mae(y_val, val_preds), 4),
        }

        # test metrics
        if len(X_test) > 0:
            test_preds = np.maximum(0, model.predict(X_test))
            val_metrics["test_wape"] = round(wape(y_test, test_preds), 4)
            val_metrics["test_rmse"] = round(rmse(y_test, test_preds), 4)
            val_metrics["test_mae"] = round(mae(y_test, test_preds), 4)

        results[model_name] = val_metrics
        print(f"\n  {model_name.upper()}:")
        for k, v in val_metrics.items():
            print(f"    {k}: {v}")

    # baseline: seasonal naive
    # need this to show our ML models actually beat something
    from agents.forecaster import seasonal_naive_forecast
    val_by_group = val.groupby(["item_id", "store_id"])
    naive_preds = []
    naive_actuals = []
    for (item_id, store_id), group in val_by_group:
        train_mask = (
            (df["item_id"] == item_id) &
            (df["store_id"] == store_id) &
            (df["split"] == "train")
        )
        train_series = df.loc[train_mask, "sales"]
        if len(train_series) < 7:
            continue
        preds = seasonal_naive_forecast(train_series, len(group))
        naive_preds.extend(preds[:len(group)])
        naive_actuals.extend(group["sales"].values)

    if naive_preds:
        naive_preds = np.array(naive_preds)
        naive_actuals = np.array(naive_actuals)
        results["seasonal_naive"] = {
            "val_wape": round(wape(naive_actuals, naive_preds), 4),
            "val_rmse": round(rmse(naive_actuals, naive_preds), 4),
            "val_mae": round(mae(naive_actuals, naive_preds), 4),
        }
        print(f"\n  SEASONAL NAIVE (baseline):")
        for k, v in results["seasonal_naive"].items():
            print(f"    {k}: {v}")

    # save results
    results_df = pd.DataFrame(results).T
    results_df.index.name = "model"
    results_df.to_csv(RESULTS_DIR / "full_evaluation.csv")

    print(f"\n{'=' * 50}")
    print("COMPARISON:")
    print("=" * 50)
    print(results_df.to_string())
    print(f"\nSaved to {RESULTS_DIR / 'full_evaluation.csv'}")

    return results_df


if __name__ == "__main__":
    evaluate_forecasts()
