import json
from pathlib import Path

import pandas as pd
import torch
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from .model import WineClassifier, to_tensors
from .tracking import MODEL_PATH, RUN_ID_PATH, configure_tracking

TEST_DATA = Path("data/prepared/test.csv")
METRICS_PATH = Path("metrics.json")


def main():
    torch.set_num_threads(1)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = WineClassifier(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    features, targets = to_tensors(pd.read_csv(TEST_DATA), checkpoint["feature_columns"])

    with torch.inference_mode():
        logits = model(features)
        predictions = logits.argmax(dim=1).numpy()
        metrics = {
            "test_accuracy": float(accuracy_score(targets.numpy(), predictions)),
            "test_f1_macro": float(f1_score(targets.numpy(), predictions, average="macro")),
            "test_loss": nn.functional.cross_entropy(logits, targets).item(),
        }

    configure_tracking()
    client = MlflowClient()
    run_id = RUN_ID_PATH.read_text().strip()
    for name, value in metrics.items():
        client.log_metric(run_id, name, value)

    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    client.log_artifact(run_id, str(METRICS_PATH))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
