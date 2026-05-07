# Forecasting Service Configuration
import os

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "trained_models")
DATA_FILE = os.path.join(DATA_DIR, "Forecasting_Case_Study_Cleaned.xlsx")

# ── Forecasting Settings ──
FORECAST_HORIZON = 8       # weeks to forecast
RESAMPLE_FREQ = "W-SUN"    # resample to weekly (Sunday)
TEST_SIZE = 8              # last N weeks held out for validation
MIN_TRAIN_SIZE = 20        # minimum weeks needed to train

# ── Model Names ──
MODEL_ARIMA = "ARIMA"
MODEL_ETS = "ExponentialSmoothing"
MODEL_PROPHET = "Prophet"
MODEL_XGBOOST = "XGBoost"
MODEL_LSTM = "LSTM"

ALL_MODELS = [MODEL_ARIMA, MODEL_ETS, MODEL_PROPHET, MODEL_XGBOOST, MODEL_LSTM]

# ── Evaluation ──
PRIMARY_METRIC = "MAPE"    # metric used for model selection (lower is better)

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
