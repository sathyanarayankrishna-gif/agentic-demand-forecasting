# settings.py - all the config stuff in one place
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# paths
ROOT_DIR = Path(__file__).parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
DATA_FEATURES = ROOT_DIR / "data" / "features"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = ROOT_DIR / "logs"

# make sure all the dirs exist
for d in [DATA_RAW, DATA_PROCESSED, DATA_FEATURES, MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# dataset paths
M5_RAW = DATA_RAW / "m5"
WALMART_RAW = DATA_RAW / "walmart"
NOAA_RAW = DATA_RAW / "noaa"

# LLM backend - either groq cloud or ollama local
LLM_BACKEND = os.getenv("LLM_BACKEND", "groq")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama3-70b-8192"   # free tier on groq

# ollama stuff (runs locally, no api key needed which is nice)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# train/val/test split dates
# M5 data goes from 2011-01-29 to 2016-06-19
TRAIN_END = "2016-03-27"      # ~5 yrs training
VAL_START = "2016-03-28"
VAL_END = "2016-05-22"        # 56 days val
TEST_START = "2016-05-23"
TEST_END = "2016-06-19"       # 28 days test

# forecasting params
FORECAST_HORIZON = 28          # predict 28 days ahead
TOP_N_ITEMS = 50               # top 50 items by sales (keeps memory manageable)
PILOT_STORES = ["CA_1", "TX_1", "WI_1"]  # 3 stores for now

# inventory params
LEAD_TIME_DAYS = 3
SERVICE_LEVEL = 0.95           # 95% service level target
HOLDING_COST_PER_UNIT = 0.05   # $/unit/day
STOCKOUT_COST_PER_UNIT = 2.50  # $/unit lost sale

# agent stuff
MAX_CRITIC_REVISIONS = 2       # how many times critic can reject
CONFIDENCE_THRESHOLD = 0.6    # below this = low confidence
