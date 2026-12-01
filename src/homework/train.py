import hashlib
import os
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
import torch
import yaml
from torch import nn

from .model import WineClassifier, to_tensors
from .tracking import EXPERIMENT, MODELS_DIR, MODEL_PATH, RUN_ID_PATH, configure_tracking

TRAIN_DATA = Path("data/prepared/train.csv")


def main():
    params = yaml.safe_load(Path("params.yaml").read_text())["train"]
    data = pd.read_csv(TRAIN_DATA)
    feature_columns = data.columns.drop("target").tolist()
    features, targets = to_tensors(data, feature_columns)
    model_params = {
        "input_size": len(feature_columns),
        "hidden_size": params["hidden_size"],
        "bottleneck_size": params["bottleneck_size"],
        "dropout": params["dropout"],
        "num_classes": int(data["target"].nunique()),
    }

    torch.set_num_threads(1)
    torch.manual_seed(params["seed"])
    model = WineClassifier(**model_params)
    model.fit_normalization(features)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    criterion = nn.CrossEntropyLoss()
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    train_data_md5 = hashlib.md5(TRAIN_DATA.read_bytes(), usedforsecurity=False).hexdigest()
    experiment_name = os.environ.get("DVC_EXP_NAME", "baseline")

    configure_tracking()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=experiment_name) as run:
        mlflow.log_params(params)
        mlflow.set_tags(
            {
                "dataset": "UCI Wine",
                "git_commit": git_commit,
                "train_data_md5": train_data_md5,
                "dvc_exp": experiment_name,
            }
        )
        for epoch in range(params["epochs"]):
            optimizer.zero_grad()
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()
            mlflow.log_metric("train_loss", loss.item(), step=epoch)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_params": model_params,
                "feature_columns": feature_columns,
                "state_dict": model.state_dict(),
            },
            MODEL_PATH,
        )
        mlflow.log_artifact(str(MODEL_PATH))

    RUN_ID_PATH.write_text(f"{run.info.run_id}\n")
    print(f"Final train loss={loss.item():.4f}, MLflow run ID={run.info.run_id}")


if __name__ == "__main__":
    main()
