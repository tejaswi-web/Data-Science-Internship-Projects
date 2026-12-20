
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# Forecasting configuration
FORECAST_HORIZON = 28
FREQUENCY = "D"

# Inventory configuration
SERVICE_LEVEL = 0.95
LEAD_TIME_DAYS = 7
HOLDING_COST_RATE = 0.05

# Reproducibility
RANDOM_STATE = 42

# Create output directory if missing
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("DemandPulse configuration loaded successfully!")
