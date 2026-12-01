import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from src.preprocessing import preprocess_data

MIN_PRODUCTION_SAMPLES = 5


def detect_drift():

    reference_data = pd.read_csv("data/processed/train.csv")
    production_data = pd.read_csv("logs/predictions.csv")

    if len(production_data) < MIN_PRODUCTION_SAMPLES:
        raise ValueError(
            f"At least {MIN_PRODUCTION_SAMPLES} production predictions are required "
            f"for drift detection; found {len(production_data)}."
        )

    reference_data = preprocess_data(reference_data)
    production_data = preprocess_data(production_data)

    drift_results = []

    for feature in reference_data.columns:

        reference = reference_data[feature].dropna()
        production = production_data[feature].dropna()

        if pd.api.types.is_numeric_dtype(reference):

            # Numerical feature: Kolmogorov-Smirnov test
            test_name = "KS"
            statistic, p_value = ks_2samp(reference, production)

        else:

            # Categorical feature: Chi-Square test on category counts
            test_name = "Chi-Square"
            values = pd.concat([reference, production]).tolist()
            source = ["reference"] * len(reference) + ["production"] * len(production)
            statistic, p_value, _, _ = chi2_contingency(pd.crosstab(values, source))

        drift_results.append({
            "feature": feature,
            "test": test_name,
            "statistic": statistic,
            "p_value": p_value,
            "drift_detected": p_value < 0.05
        })

    drift_report = pd.DataFrame(drift_results)

    drift_report.to_csv("reports/data_drift_report.csv", index=False)

    return drift_report


if __name__ == "__main__":

    report = detect_drift()

    print(report.round(4).to_string(index=False))

    print("\nTotal Features:", len(report))
    print("Drifted Features:", report["drift_detected"].sum())
