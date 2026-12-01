import os
from pathlib import Path

import mlflow

EXPERIMENT = "wine-classifier"
MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "model.pt"
RUN_ID_PATH = MODELS_DIR / "run_id.txt"


def configure_tracking():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
