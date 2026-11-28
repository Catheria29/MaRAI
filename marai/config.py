"""Shared constants and paths for MaRAI."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic" / "maternal_health_risk_synthetic.csv"
REAL_SAMPLE_PATH = DATA_DIR / "raw" / "maternal_health_risk_real_sample.csv"

MODEL_PATH = ROOT / "models" / "marai_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

# Order matters: it is the order the model was trained with and the order the app
# sends features in.
FEATURES = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate",
]

TARGET_COLUMN = "RiskLevel"

LABEL_TO_INT = {"low risk": 0, "mid risk": 1, "high risk": 2}
INT_TO_LABEL = {0: "Low risk", 1: "Mid risk", 2: "High risk"}
