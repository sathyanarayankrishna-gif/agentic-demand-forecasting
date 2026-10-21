"""
Forecaster agent - trains models and generates predictions
uses xgboost, lightgbm, holt-winters, and seasonal naive as baseline
"""
import sys
import warnings
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATA_FEATURES, MODELS_DIR, RESULTS_DIR,
    FORECAST_HORIZON, PILOT_STORES,
    TRAIN_END, VAL_START, VAL_END, TEST_START,
)
from config.schemas import ForecastRecord


# features we feed into the tree models
FEATURE_COLS = [
    "day_of_week", "day_of_month", "week_of_year", "month", "quarter",
    "is_weekend", "is_month_start", "is_month_end",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
    "rolling_std_7", "rolling_std_14", "rolling_std_28",
    "sell_price", "price_change_pct", "price_vs_cat",
    "has_event", "is_snap",
    "temp_avg_c", "is_rainy", "is_snowy", "temp_deviation",
]


def load_features(sample_frac=None) -> pd.DataFrame:
    """Load features with batched reading to avoid OOM."""
    import pyarrow.parquet as pq
    import gc as _gc

    path = DATA_FEATURES / "m5_features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature store not found at {path}.\n"
            "Run 'python data/data_pipeline.py' first."
        )

    keep = ["item_id", "store_id", "date", "sales", "split"] + FEATURE_COLS

    # read just item_id to find unique items
    items_col = pq.read_table(path, columns=["item_id"]).to_pandas()
    unique = items_col["item_id"].unique()
    del items_col; _gc.collect()

    frac = sample_frac or 0.1
    np.random.seed(42)
    pick = set(np.random.choice(
        unique, size=max(1, int(len(unique) * frac)), replace=False
    ))
    del unique; _gc.collect()

    chunks = []
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=500_000, columns=keep
    ):
        c = batch.to_pandas()
        c = c[c["item_id"].isin(pick)]
        if len(c):
            chunks.append(c)

    df = pd.concat(chunks, ignore_index=True)
    del chunks; _gc.collect()
    df["date"] = pd.to_datetime(df["date"])
    print(f"  Loaded {len(df):,} rows ({frac:.0%} sample)")
    return df

# --- seasonal naive (baseline) ---
# just repeats last week's sales. simple but surprisingly decent

def seasonal_naive_forecast(series: pd.Series, horizon: int, period: int = 7) -> np.ndarray:
    # predict using same day from last week
    # eg if last monday was 10 units, next monday = 10
    forecasts = []
    values = series.values
    for h in range(horizon):
        idx = len(values) - period + (h % period)
        if idx >= 0:
            forecasts.append(max(0, values[idx]))
        else:
            forecasts.append(max(0, values[-1]))  # fallback
    return np.array(forecasts)


# --- holt-winters exponential smoothing ---

def holtwinters_forecast(series: pd.Series, horizon: int) -> np.ndarray:
    # weekly seasonality with additive trend
    # TODO: try multiplicative? might work better for some items
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    try:
        if len(series) < 14:
            return seasonal_naive_forecast(series, horizon)

        model = ExponentialSmoothing(
            series.values,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)

        preds = model.forecast(horizon)
        return np.maximum(0, preds)  # sales cant be negative
    except Exception:
        return seasonal_naive_forecast(series, horizon)


# --- xgboost / lightgbm training ---

def train_tree_model(df: pd.DataFrame, model_type: str = "xgboost"):
    """Train a global tree model across all item-stores."""
    print(f"\nTraining {model_type.upper()} model...")

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()

    # only use rows where we have lag features
    available_cols = [c for c in FEATURE_COLS if c in train.columns]
    train = train.dropna(subset=["lag_1", "lag_7"])
    val = val.dropna(subset=["lag_1", "lag_7"])

    X_train = train[available_cols].fillna(0)
    y_train = train["sales"]
    X_val = val[available_cols].fillna(0)
    y_val = val["sales"]

    print(f"  Train: {len(X_train):,} rows | Val: {len(X_val):,} rows")
    print(f"  Features: {len(available_cols)}")

    if model_type == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,  # for reproducibility
            n_jobs=-1,
            verbosity=0,
        )
    else:  # lightgbm
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
    )

    # check how we did on validation
    val_preds = np.maximum(0, model.predict(X_val))
    rmse = np.sqrt(mean_squared_error(y_val, val_preds))
    mae = mean_absolute_error(y_val, val_preds)
    wape = np.sum(np.abs(y_val - val_preds)) / max(np.sum(np.abs(y_val)), 1)

    print(f"  Validation RMSE: {rmse:.3f}")
    print(f"  Validation MAE:  {mae:.3f}")
    print(f"  Validation WAPE: {wape:.3f}")

    # save model
    model_path = MODELS_DIR / f"{model_type}_forecaster.joblib"
    joblib.dump(model, model_path)
    print(f"  ✓ Model saved: {model_path}")

    # feature importance - useful for the report
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": available_cols,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)
        importance.to_csv(RESULTS_DIR / f"{model_type}_feature_importance.csv", index=False)
        print(f"  Top features: {importance.head(5)['feature'].tolist()}")

    return model, {"rmse": rmse, "mae": mae, "wape": wape}


# the main forecaster agent class
class ForecasterAgent:
    """
    Runs multiple models, picks the best one,
    returns forecasts in the agreed schema format.
    """

    def __init__(self):
        self.df = load_features()
        self.models = {}
        self.metrics = {}

        # try loading pre-trained models from disk
        for name in ["xgboost", "lightgbm"]:
            path = MODELS_DIR / f"{name}_forecaster.joblib"
            if path.exists():
                self.models[name] = joblib.load(path)
                print(f"  Loaded {name} model from disk.")

    def _get_series(self, item_id: str, store_id: str, split: str = "train") -> pd.Series:
        mask = (
            (self.df["item_id"] == item_id) &
            (self.df["store_id"] == store_id) &
            (self.df["split"].isin(["train"] if split == "train" else ["train", "val"]))
        )
        subset = self.df[mask].sort_values("date")
        return subset.set_index("date")["sales"]

    def _get_features(self, item_id: str, store_id: str) -> pd.DataFrame:
        # get feature rows for validation period
        mask = (
            (self.df["item_id"] == item_id) &
            (self.df["store_id"] == store_id) &
            (self.df["split"] == "val")
        )
        subset = self.df[mask].sort_values("date")
        available_cols = [c for c in FEATURE_COLS if c in subset.columns]
        return subset, available_cols

    def predict(self, item_id: str, store_id: str,
                horizon: int = FORECAST_HORIZON) -> list[ForecastRecord]:
        """Generate forecasts using multiple models and pick the best."""
        series = self._get_series(item_id, store_id, split="all")
        last_date = series.index.max()
        future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon)]

        results = {}

        # 1. seasonal naive
        results["seasonal_naive"] = seasonal_naive_forecast(series, horizon)

        # 2. holt-winters
        results["holtwinters"] = holtwinters_forecast(series, horizon)

        # 3. xgboost
        if "xgboost" in self.models:
            try:
                subset, feat_cols = self._get_features(item_id, store_id)
                if len(subset) >= horizon:
                    X = subset[feat_cols].fillna(0).head(horizon)
                    preds = np.maximum(0, self.models["xgboost"].predict(X))
                    results["xgboost"] = preds
            except Exception:
                pass

        # 4. lightgbm
        if "lightgbm" in self.models:
            try:
                subset, feat_cols = self._get_features(item_id, store_id)
                if len(subset) >= horizon:
                    X = subset[feat_cols].fillna(0).head(horizon)
                    preds = np.maximum(0, self.models["lightgbm"].predict(X))
                    results["lightgbm"] = preds
            except Exception:
                pass

        # pick best model - prefer tree models since they usually do better
        # TODO: actually compare WAPE on val set instead of just preferring xgb?
        if "xgboost" in results:
            best_model = "xgboost"
        elif "lightgbm" in results:
            best_model = "lightgbm"
        elif "holtwinters" in results:
            best_model = "holtwinters"
        else:
            best_model = "seasonal_naive"

        best_preds = results[best_model]
        # print(f"  using {best_model} for {item_id}")

        # build output records
        records = []
        for i in range(min(horizon, len(best_preds))):
            records.append(ForecastRecord(
                item_id=item_id,
                store_id=store_id,
                date=future_dates[i],
                predicted_sales=round(float(best_preds[i]), 2),
                model_used=best_model,
            ))

        return records


def train_all():
    """Train all models and compare."""
    print("=" * 55)
    print("  FORECASTER AGENT - Training All Models")
    print("=" * 55)

    df = load_features(sample_frac=0.3)
    import gc; gc.collect()
    results = {}

    # train xgboost
    _, metrics = train_tree_model(df, "xgboost")
    results["xgboost"] = metrics

    # train lightgbm
    _, metrics = train_tree_model(df, "lightgbm")
    results["lightgbm"] = metrics

    # compare results
    comparison = pd.DataFrame(results).T
    comparison.index.name = "model"
    comparison.to_csv(RESULTS_DIR / "forecast_comparison.csv")
    print("\n" + "=" * 50)
    print("MODEL COMPARISON (Validation Set)")
    print("=" * 50)
    print(comparison.to_string())
    print(f"\n✓ Results saved to {RESULTS_DIR / 'forecast_comparison.csv'}")
    print(f"\nNext step: python agents/uncertainty.py --calibrate")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--train":
        train_all()
    elif len(sys.argv) >= 4 and sys.argv[1] == "--predict":
        store_id = sys.argv[2]
        item_id = sys.argv[3]
        agent = ForecasterAgent()
        forecasts = agent.predict(item_id, store_id)
        print(f"\nForecasts for {item_id} @ {store_id}:")
        for f in forecasts[:5]:
            print(f"  {f.date}: {f.predicted_sales:.1f} ({f.model_used})")
        print(f"  ... ({len(forecasts)} total)")
    else:
        print("Usage:")
        print("  python agents/forecaster.py --train")
        print("  python agents/forecaster.py --predict CA_1 FOODS_3_090")
