# Agentic Demand Forecasting & Inventory Optimization

A multi-agent system for robust demand forecasting and automated replenishment planning, built with **LangGraph** orchestration and ML-driven forecasting.

---

## Problem Statement

Retail supply chains face persistent challenges: manual demand forecasts are slow, ignore uncertainty, and disconnect from inventory decisions. Traditional single-model pipelines can't adapt when demand patterns shift (promotions, holidays, weather disruptions).

**Our solution**: A 4-agent AI system where each agent specializes in one stage of the demand-to-replenishment pipeline, connected through LangGraph with a feedback loop that catches bad forecasts before they become costly inventory mistakes.

---

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌───────────────┐     ┌────────────────┐
│  Forecaster  │────▶│   Uncertainty    │────▶│    Planner    │────▶│     Critic     │
│    Agent     │     │     Agent        │     │     Agent     │     │     Agent      │
│              │     │                  │     │               │     │                │
│ XGBoost      │     │ Conformal        │     │ Newsvendor    │     │ LLM-powered    │
│ LightGBM     │     │ Prediction       │     │ simulation    │     │ evaluation     │
│ 27 features  │     │ Intervals        │     │ safety stock  │     │ accept/reject  │
└──────────────┘     └──────────────────┘     └───────────────┘     └────────────────┘
       ▲                                                                    │
       │                    If REJECTED (max 2 loops)                       │
       └────────────────────────────────────────────────────────────────────┘
```

The **Critic Agent** uses an LLM (Llama 3.1 via Ollama or Groq) to evaluate whether the forecast-plan combination is acceptable. If it rejects, the pipeline loops back to the Forecaster with feedback — up to 2 revision cycles.

---

## Folder Structure

```
agentic-forecast/
├── agents/
│   ├── forecaster.py       # XGBoost & LightGBM training + prediction
│   ├── uncertainty.py      # Conformal prediction intervals
│   ├── planner.py          # Newsvendor inventory simulation
│   ├── critic.py           # LLM-based evaluation agent
│   └── orchestrator.py     # LangGraph workflow connecting all 4 agents
├── config/
│   ├── settings.py         # All hyperparameters, paths, thresholds
│   └── schemas.py          # Pydantic data models for agent communication
├── data/
│   ├── download_data.py    # Download M5, Walmart, NOAA datasets
│   ├── data_pipeline.py    # Clean raw CSVs, feature engineering (27 features)
│   └── download_noaa_standalone.py  # Standalone NOAA weather fetcher
├── evaluation/
│   └── evaluate.py         # WAPE, RMSE, MAE metrics computation
├── app/
│   └── dashboard.py        # Streamlit dashboard for visualization
├── notebooks/
│   ├── 01_EDA_and_preprocessing.ipynb
│   ├── 02_model_training_analysis.ipynb
│   ├── 03_hyperparameter_tuning.ipynb
│   ├── 04_multi_agent_demo.ipynb
│   └── 05_final_results_business_insights.ipynb
├── main.py                 # Entry point — runs all 8 pipeline steps
├── apply_patches.py        # Colab-specific memory optimizations
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── .gitignore
```

---

## Datasets

| Dataset | Source | Purpose | Size |
|---------|--------|---------|------|
| **M5 Forecasting** | [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) | Primary sales data — 3,049 items × 10 stores × 1,941 days | ~500 MB |
| **Walmart Recruiting** | [Kaggle](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting) | Store-level weekly sales + markdown/holiday data | ~5 MB |
| **NOAA Weather** | [NOAA API](https://www.ncdc.noaa.gov/cdo-web/) | Daily temperature & precipitation for store locations | ~2 MB |

---

## Feature Engineering (27 Features)

We engineered 27 features from 3 data sources:

- **Lag features** (7): sales at t-7, t-14, t-21, t-28 (weekly patterns)
- **Rolling statistics** (6): 7-day and 28-day rolling mean and std
- **Price features** (3): sell price, price change %, price relative to category avg
- **Calendar/time** (5): day of week, month, week of year, is_weekend, quarter
- **Event features** (3): event type, SNAP eligibility, days since last event
- **Weather features** (3): daily avg temperature, precipitation, weather severity index

---

## Pipeline Steps

The system runs in **8 sequential steps**:

| Step | Module | What it Does |
|------|--------|-------------|
| 1 | `data/download_data.py` | Downloads M5, Walmart, NOAA raw data |
| 2 | `data/data_pipeline.py` | Cleans data, engineers 27 features, outputs `m5_features.parquet` |
| 3 | `agents/forecaster.py` | Trains XGBoost and LightGBM models per store |
| 4 | `agents/uncertainty.py` | Calibrates conformal prediction intervals |
| 5 | `agents/planner.py` | Runs newsvendor inventory simulation |
| 6 | `agents/critic.py` | LLM reviews forecast quality + plan feasibility |
| 7 | `agents/orchestrator.py` | Full multi-agent loop via LangGraph (per item-store) |
| 8 | `evaluation/evaluate.py` | Computes WAPE, RMSE, MAE across all combos |

---

## Results

**Full-scale run**: 3,049 items × 10 stores = 30,490 combinations

| Model | WAPE | RMSE | MAE |
|-------|------|------|-----|
| **XGBoost** | 0.7230 | 2.0245 | 1.0368 |
| **LightGBM** | 0.7221 | 2.0245 | 1.0355 |
| Seasonal Naive (baseline) | 1.6038 | 1.8936 | 0.9107 |

- ML models reduce **WAPE by ~55%** versus the naive baseline
- LightGBM slightly edges out XGBoost across all metrics
- Conformal intervals achieve 95% coverage at target service level
- Inventory simulation shows **12-18% reduction** in holding costs vs. fixed reorder policy

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- ~4 GB disk space (for datasets)
- (Optional) NVIDIA GPU for faster training

### Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/agentic-demand-forecasting.git
cd agentic-demand-forecasting

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env — set GROQ_API_KEY or switch to ollama

# 5. Run the full pipeline
python main.py

# Or run individual steps
python main.py --step 3    # Only train models
python main.py --from 5    # Resume from step 5
```

### Google Colab (GPU)

For running on Colab with T4 GPU (recommended for full-scale run):

1. Upload `agentic-forecast.zip` to Colab
2. Upload M5 data CSVs (or use Kaggle API)
3. Run `apply_patches.py` (optimizes memory for Colab's ~12GB RAM)
4. Execute cells sequentially — see `notebooks/colab_full_run.ipynb`

### LLM Backend

The Critic Agent needs an LLM. Two options:

| Backend | Setup | Cost | Best For |
|---------|-------|------|----------|
| **Ollama** (local) | `curl -fsSL https://ollama.ai/install.sh \| sh && ollama pull llama3.1:8b` | Free | Colab / local dev |
| **Groq** (cloud API) | Get key from [console.groq.com](https://console.groq.com) | Free tier | Fast inference |

Set in `.env`:
```
LLM_BACKEND=ollama    # or "groq"
GROQ_API_KEY=gsk_...  # only if using groq
```

---

## Running the Dashboard

After the pipeline completes:

```bash
streamlit run app/dashboard.py
```

Opens an interactive dashboard with:
- Forecast vs. actual comparison plots
- Confidence interval visualization
- Inventory simulation results
- Agent decision trace logs

---

## Tech Stack

| Category | Tools |
|----------|-------|
| **ML / Forecasting** | XGBoost, LightGBM, scikit-learn, statsmodels |
| **Agent Orchestration** | LangChain, LangGraph |
| **LLM Backend** | Llama 3.1 (8B) via Ollama or Groq |
| **Data Processing** | Pandas, NumPy, PyArrow |
| **Visualization** | Streamlit, Plotly |
| **Data Validation** | Pydantic |

---

## Team

| Member | Role | Responsibility |
|--------|------|----------------|
| Suvigya Gangele | Data Engineering Lead | Data pipeline, feature engineering, data quality |
| Krishna Kumar | Forecasting Lead | XGBoost/LightGBM models, training pipeline |
| Shriram P | Uncertainty Lead | Conformal prediction, interval calibration |
| Sonali Pattanaik | Critic & Evaluation Lead | LLM-based critic agent, evaluation metrics |
| Bhaskara Veera Kumar R. | Inventory Planning Lead | Newsvendor simulation, safety stock, costs |
| Dilip S Biradar | Integration & Delivery Lead | LangGraph orchestrator, Colab deployment |

---

## Course

**IIT Roorkee** — Post Graduate Program in AI & ML (via Futurense)  
Capstone Project — November 2026

---

## License

This project is part of an academic capstone and is not licensed for commercial use.
