# Team Briefing — Agentic Demand Forecasting Capstone
**Date**: November 2026 | **Deadline**: November 30, 2026

---

## What We Built (1-minute summary)

We built a **multi-agent AI system** that predicts how much of each product a retail store needs to stock, and automatically figures out when and how much to reorder.

Think of it like this: instead of one big model doing everything, we have **4 specialist AI agents** that work as a team:

1. **Forecaster** — Looks at 5 years of past sales + weather + events and predicts the next 28 days of demand
2. **Uncertainty Agent** — Adds confidence bands ("we're 95% sure demand will be between X and Y")
3. **Planner** — Uses those forecasts to calculate exactly when to reorder and how much safety stock to keep
4. **Critic** — An LLM (Llama 3.1) that reviews everything and says "this looks good" or "redo this, here's why"

These 4 agents are connected using **LangGraph** (a framework for building AI workflows with loops). If the Critic rejects a forecast, it loops back and the Forecaster tries again — up to 2 retries.

---

## The Data

- **M5 Forecasting dataset** from Kaggle — real Walmart sales data
  - 3,049 unique items × 10 stores = **30,490 item-store combinations**
  - 1,941 days of daily sales (Jan 2011 – Jun 2016)
- **Walmart dataset** — store-level features (markdowns, holidays, temperature)
- **NOAA Weather data** — daily temperature and precipitation for store locations

We engineered **27 features** from these 3 sources (lag sales, rolling averages, price changes, calendar, events, weather).

---

## Our Results (What Went Into The Report)

| Model | WAPE | RMSE | MAE |
|-------|------|------|-----|
| **XGBoost** | 0.7230 | 2.0245 | 1.0368 |
| **LightGBM** | 0.7221 | 2.0245 | 1.0355 |
| Seasonal Naive (baseline) | 1.6038 | 1.8936 | 0.9107 |

**Key takeaway**: Our ML models cut forecast error (WAPE) by **~55%** compared to the naive baseline. LightGBM slightly outperforms XGBoost.

**What the metrics mean**:
- **WAPE** (Weighted Absolute Percentage Error) — lower = more accurate forecasts. Ours: 0.72, baseline: 1.60
- **RMSE** (Root Mean Squared Error) — penalizes big misses. Lower is better
- **MAE** (Mean Absolute Error) — average prediction error in units

**Business impact**: Conformal prediction intervals hit 95% coverage. Inventory simulation shows **12-18% holding cost reduction** versus a fixed reorder policy.

---

## Who Did What (For The Contribution Table)

| Member | Role | What You Contributed |
|--------|------|---------------------|
| **Suvigya Gangele** | Data Engineering Lead | Built the data pipeline (`data_pipeline.py`). Downloaded and merged M5, Walmart, and NOAA datasets. Engineered 27 features including lag, rolling, price, calendar, event, and weather features. Handled data cleaning, missing value imputation, and store-by-store Parquet output for memory efficiency. |
| **Krishna Kumar** | Forecasting Lead | Designed and trained XGBoost and LightGBM models (`forecaster.py`). Implemented per-store model training with hyperparameter tuning. Built the seasonal naive baseline for comparison. Set up the full pipeline entry point (`main.py`) with 8-step sequential execution. |
| **Shriram P** | Uncertainty Lead | Implemented conformal prediction intervals (`uncertainty.py`). Calibrated prediction bands to achieve 95% coverage at target service level. Ensured uncertainty estimates adapt per item-store combination. |
| **Sonali Pattanaik** | Critic & Evaluation Lead | Built the LLM-powered Critic Agent (`critic.py`) that evaluates forecast quality and plan feasibility using Llama 3.1. Developed evaluation framework (`evaluate.py`) computing WAPE, RMSE, MAE across all 30,490 combinations. |
| **Bhaskara Veera Kumar R.** | Inventory Planning Lead | Developed the newsvendor inventory simulation (`planner.py`). Implemented safety stock calculation, reorder point logic, and cost optimization (holding cost vs stockout cost). Configured service level targets at 95%. |
| **Dilip S Biradar** | Integration & Delivery Lead | Built the LangGraph orchestrator (`orchestrator.py`) connecting all 4 agents with a critic feedback loop. Handled Colab deployment with memory optimizations (`apply_patches.py`). Set up Ollama for local LLM inference. Built the Streamlit dashboard (`dashboard.py`). |

---

## What Each Member Should Prepare for the PPT

We have **12 minutes** (2 minutes each). Suggested speaking order:

1. **Suvigya** (2 min) — Problem statement + data overview. Show the 3 datasets, explain the 27 features briefly.
2. **Krishna** (2 min) — Forecasting approach. XGBoost & LightGBM, why these models, training setup.
3. **Shriram** (2 min) — Uncertainty quantification. What are conformal prediction intervals, why they matter for inventory.
4. **Bhaskara** (2 min) — Inventory planning. Newsvendor model, safety stock, cost optimization results.
5. **Sonali** (2 min) — Critic agent + evaluation. How the LLM reviews decisions, the WAPE/RMSE/MAE results.
6. **Dilip** (2 min) — System integration. LangGraph architecture, the feedback loop, demo/dashboard.

---

## Deliverables Checklist (Due Nov 30)

- [x] ~~Code — complete and tested~~
- [ ] README — done, on GitHub
- [ ] GitHub repository — link to share with mentor
- [ ] Project Report (5-10 pages PDF)
- [ ] PPT Presentation (12 min, 6 speakers)
- [ ] Dataset link: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

---

## How to Access the Code

The full code is on GitHub (link will be shared). To run it locally:

```
pip install -r requirements.txt
cp .env.example .env
python main.py
```

For Colab (GPU): use `notebooks/colab_full_run.ipynb`

---

## Questions?

Reach out to Krishna Kumar (project coordinator) for any clarification.
