from pathlib import Path

import joblib
import yaml


OUTPUT_PATH = Path("models/selected_features.pkl")


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    features = params["selected_features"]
    if not features:
        raise ValueError("selected_features must contain at least one feature")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(features, OUTPUT_PATH)
    print(f"Saved {len(features)} selected features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
