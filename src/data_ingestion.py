from pathlib import Path

import pandas as pd


RAW_PATH = Path("data/raw/app_subscription_cancellation_dataset.csv")
OUTPUT_PATH = Path("data/ingested/app_subscription.csv")
TARGET = "churn_next_month"


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_PATH}. Ensure the raw CSV is present in the repository.")

    data = pd.read_csv(RAW_PATH)
    if data.empty:
        raise ValueError("The input dataset is empty.")
    if TARGET not in data.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Ingested {len(data)} rows into {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
