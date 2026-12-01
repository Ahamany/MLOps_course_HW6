from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from .fetch_data import RAW_DATA

PREPARED_DATA = Path("data/prepared")


def main():
    params = yaml.safe_load(Path("params.yaml").read_text())["prepare"]
    data = pd.read_csv(RAW_DATA)
    train, test = train_test_split(
        data,
        test_size=params["test_size"],
        random_state=params["seed"],
        stratify=data["target"],
    )
    PREPARED_DATA.mkdir(parents=True, exist_ok=True)
    train.to_csv(PREPARED_DATA / "train.csv", index=False)
    test.to_csv(PREPARED_DATA / "test.csv", index=False)
    print(f"Prepared {len(train)} train and {len(test)} test objects")


if __name__ == "__main__":
    main()
