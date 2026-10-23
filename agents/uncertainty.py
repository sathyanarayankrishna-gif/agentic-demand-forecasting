"""
Uncertainty agent - adds prediction intervals to the forecasts
uses quantile regression + conformal prediction
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import (
    DATA_FEATURES, MODELS_DIR, RESULTS_DIR,
    FORECAST_HORIZON, CONFIDENCE_THRESHOLD,
)
from config.schemas import ForecastRecord, UncertaintyRecord
from agents.forecaster import FEATURE_COLS, load_features


# --- quantile regression model ---
# this took a while to figure out, basically instead of predicting
# just the mean we predict multiple percentiles (5th, 10th, 50th, 90th, 95th)

def train_quantile_models(df: pd.DataFrame):
    """Train LightGBM for different quantiles to get prediction intervals."""
    from lightgbm import LGBMRegressor

    print("\nTraining quantile regression models...")

    train = df[df["split"] == "train"].dropna(subset=["lag_1", "lag_7"]).copy()
    available_cols = [c for c in FEATURE_COLS if c in train.columns]
    X_train = train[available_cols].fillna(0)
    y_train = train["sales"]

    # TODO: maybe try different quantile values?
    quantiles = {
        "q05": 0.05,
        "q10": 0.10,
        "q50": 0.50,
        "q90": 0.90,
        "q95": 0.95,
    }

    models = {}
    for name, alpha in quantiles.items():
        print(f"  Training {name} (alpha={alpha})...")
        model = LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        models[name] = model

    # save all quantile models
    model_path = MODELS_DIR / "quantile_models.joblib"
    joblib.dump(models, model_path)
    print(f"  ✓ Quantile models saved: {model_path}")
    return models


# conformal prediction
# the idea is pretty simple - use validation residuals to create intervals
# that are gauranteed to have the right coverage regardless of distribution

def compute_conformal_scores(df: pd.DataFrame, model) -> np.ndarray:
    """Compute conformal scores from validation residuals."""
    print("\nComputing conformal prediction scores...")

    val = df[df["split"] == "val"].dropna(subset=["lag_1", "lag_7"]).copy()
    available_cols = [c for c in FEATURE_COLS if c in val.columns]
    X_val = val[available_cols].fillna(0)
    y_val = val["sales"].values

    preds = np.maximum(0, model.predict(X_val))
    residuals = np.abs(y_val - preds)

    # print(f"DEBUG residuals shape: {residuals.shape}")
    conformal_path = MODELS_DIR / "conformal_residuals.npy"
    np.save(conformal_path, residuals)
    print(f"  Residuals: mean={residuals.mean():.2f}, "
          f"median={np.median(residuals):.2f}, "
          f"95th={np.percentile(residuals, 95):.2f}")
    print(f"  ✓ Saved to {conformal_path}")

    return residuals


# uncertainty agent class
class UncertaintyAgent:
    """Takes point forecasts and adds prediction intervals + confidence scores."""

    def __init__(self):
        self.df = load_features()
        self.quantile_models = None
        self.conformal_residuals = None

        # load pre-trained models if they exist
        qm_path = MODELS_DIR / "quantile_models.joblib"
        if qm_path.exists():
            self.quantile_models = joblib.load(qm_path)
            print("  Loaded quantile models.")

        cr_path = MODELS_DIR / "conformal_residuals.npy"
        if cr_path.exists():
            self.conformal_residuals = np.load(cr_path)
            print("  Loaded conformal residuals.")

    def _compute_confidence_score(self, item_id: str, store_id: str) -> float:
        # confidence score based on volatility, trend stability, data availability
        # returns 0 (uncertain) to 1 (confident)
        mask = (
            (self.df["item_id"] == item_id) &
            (self.df["store_id"] == store_id) &
            (self.df["split"] == "train")
        )
        series = self.df.loc[mask, "sales"].values

        if len(series) < 28:
            return 0.3  # not enough data

        recent = series[-28:]

        # coefficient of variation - lower means more predictable
        cv = np.std(recent) / max(np.mean(recent), 0.1)
        cv_score = max(0, 1 - cv / 2)

        # trend stability - compare last 2 weeks
        week1_mean = np.mean(recent[:14])
        week2_mean = np.mean(recent[14:])
        trend_change = abs(week2_mean - week1_mean) / max(week1_mean, 0.1)
        trend_score = max(0, 1 - trend_change)

        # zero-sales ratio
        zero_ratio = np.mean(recent == 0)
        zero_score = 1 - zero_ratio

        # weighted average of all factors
        confidence = 0.4 * cv_score + 0.3 * trend_score + 0.3 * zero_score
        return round(float(np.clip(confidence, 0, 1)), 3)

    def evaluate(self, forecasts: list[ForecastRecord]) -> list[UncertaintyRecord]:
        """Add uncertainty bounds to forecaster predictions."""
        if not forecasts:
            return []

        item_id = forecasts[0].item_id
        store_id = forecasts[0].store_id

        confidence = self._compute_confidence_score(item_id, store_id)

        records = []
        for fc in forecasts:
            point = fc.predicted_sales

            # try quantile models first
            if self.quantile_models:
                mask = (
                    (self.df["item_id"] == item_id) &
                    (self.df["store_id"] == store_id) &
                    (self.df["split"] == "val")
                )
                val_data = self.df[mask].sort_values("date")
                available_cols = [c for c in FEATURE_COLS if c in val_data.columns]

                if len(val_data) > 0:
                    row = val_data[available_cols].fillna(0).iloc[0:1]
                    q05 = max(0, float(self.quantile_models["q05"].predict(row)[0]))
                    q10 = max(0, float(self.quantile_models["q10"].predict(row)[0]))
                    q90 = max(0, float(self.quantile_models["q90"].predict(row)[0]))
                    q95 = max(0, float(self.quantile_models["q95"].predict(row)[0]))
                else:
                    # fallback - simple percentage bands
                    q10 = point * 0.7
                    q90 = point * 1.3
                    q05 = point * 0.6
                    q95 = point * 1.5

            # conformal prediction as backup
            elif self.conformal_residuals is not None:
                band_80 = np.percentile(self.conformal_residuals, 80)
                band_95 = np.percentile(self.conformal_residuals, 95)
                q10 = max(0, point - band_80)
                q90 = point + band_80
                q05 = max(0, point - band_95)
                q95 = point + band_95

            # last resort - just use percentages
            else:
                q10 = point * 0.7
                q90 = point * 1.3
                q05 = point * 0.6
                q95 = point * 1.5

            # make sure intervals are in the right order
            q05, q10, q90, q95 = sorted([q05, q10, q90, q95])
            if q10 > point:
                q10 = point * 0.8
            if q90 < point:
                q90 = point * 1.2

            records.append(UncertaintyRecord(
                item_id=item_id,
                store_id=store_id,
                date=fc.date,
                point_forecast=point,
                lower_80=round(q10, 2),
                upper_80=round(q90, 2),
                lower_95=round(q05, 2),
                upper_95=round(q95, 2),
                confidence_score=confidence,
            ))

        return records


# calibration - check if our intervals actually contain the right % of actuals
def calibrate_and_evaluate():
    """Train quantile models and evaluate calibration."""
    print("=" * 55)
    print("  UNCERTAINTY AGENT - Calibration")
    print("=" * 55)

    df = load_features()

    # train quantile models
    qmodels = train_quantile_models(df)

    # compute conformal residuals
    point_model_path = MODELS_DIR / "xgboost_forecaster.joblib"
    if point_model_path.exists():
        point_model = joblib.load(point_model_path)
        residuals = compute_conformal_scores(df, point_model)

        # check calibration on validation
        val = df[df["split"] == "val"].dropna(subset=["lag_1", "lag_7"]).copy()
        available_cols = [c for c in FEATURE_COLS if c in val.columns]
        X_val = val[available_cols].fillna(0)
        y_val = val["sales"].values

        q10_preds = np.maximum(0, qmodels["q10"].predict(X_val))
        q90_preds = np.maximum(0, qmodels["q90"].predict(X_val))
        q05_preds = np.maximum(0, qmodels["q05"].predict(X_val))
        q95_preds = np.maximum(0, qmodels["q95"].predict(X_val))

        coverage_80 = np.mean((y_val >= q10_preds) & (y_val <= q90_preds))
        coverage_95 = np.mean((y_val >= q05_preds) & (y_val <= q95_preds))
        width_80 = np.mean(q90_preds - q10_preds)
        width_95 = np.mean(q95_preds - q05_preds)

        # print results
        print("\nCALIBRATION RESULTS (Validation Set)")
        print("-" * 40)
        print(f"  80% interval coverage: {coverage_80:.1%} (target: 80%)")
        print(f"  95% interval coverage: {coverage_95:.1%} (target: 95%)")
        print(f"  80% average width:     {width_80:.2f} units")
        print(f"  95% average width:     {width_95:.2f} units")

        cal_results = pd.DataFrame({
            "metric": ["coverage_80", "coverage_95", "width_80", "width_95"],
            "value": [coverage_80, coverage_95, width_80, width_95],
        })
        cal_results.to_csv(RESULTS_DIR / "calibration.csv", index=False)
        print(f"\n✓ Results saved to {RESULTS_DIR / 'calibration.csv'}")
    else:
        print("⚠ No point forecast model found. Run forecaster training first.")
        print("  python agents/forecaster.py --train")

    print(f"\nNext step: python agents/planner.py --simulate")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--calibrate":
        calibrate_and_evaluate()
    else:
        print("Usage: python agents/uncertainty.py --calibrate")
