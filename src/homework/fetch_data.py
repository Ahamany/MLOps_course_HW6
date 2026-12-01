from pathlib import Path

from sklearn.datasets import load_wine

RAW_DATA = Path("data/raw.csv")


def main():
    dataset = load_wine(as_frame=True)
    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    dataset.frame.to_csv(RAW_DATA, index=False)
    print(f"Loaded {len(dataset.frame)} objects into {RAW_DATA}")


if __name__ == "__main__":
    main()
