from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


INPUT_PATH = Path("data/ingested/app_subscription.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
TARGET = "churn_next_month"


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    data = pd.read_csv(INPUT_PATH).drop_duplicates().reset_index(drop=True)
    if TARGET not in data.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    train, test = train_test_split(
        data,
        test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
        stratify=data[TARGET],
    )

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    print(f"Saved training data: {TRAIN_PATH} ({len(train)} rows)")
    print(f"Saved testing data: {TEST_PATH} ({len(test)} rows)")


if __name__ == "__main__":
    main()
