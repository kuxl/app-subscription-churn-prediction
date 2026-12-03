"""Data-drift monitoring for the subscription-churn model.

Compares the training reference data with current production inputs. Numeric
features use the two-sample Kolmogorov-Smirnov test and categorical features
use the chi-square test. P-values are adjusted with Benjamini-Hochberg.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

ROOT = Path(__file__).resolve().parents[1]
TARGET = "churn_next_month"


def resolve_reference_path(root: Path = ROOT) -> Path:
    training_path = root / "data" / "processed" / "train.csv"
    if training_path.exists():
        return training_path
    return root / "data" / "reference" / "drift_reference.csv"


REFERENCE_PATH = resolve_reference_path()
REPORT_DIR = ROOT / "reports"
INFERENCE_LOG_PATH = ROOT / "data" / "monitoring" / "inference_logs.csv"
SAMPLE_CURRENT_PATH = ROOT / "data" / "monitoring" / "scheduled_sample.csv"
ALPHA = 0.05
METADATA_COLUMNS = {TARGET, "timestamp", "prediction", "churn_probability", "predicted_score"}


class InsufficientDataError(ValueError):
    """Raised when shared features lack enough observations for drift tests."""


def log_inference(input_df: pd.DataFrame, prediction: float, probability: float, log_path: Path = INFERENCE_LOG_PATH) -> None:
    """Append one prediction's original input features to the monitoring log."""
    if not isinstance(input_df, pd.DataFrame) or input_df.empty:
        raise ValueError("Cannot log an empty prediction input.")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = input_df.copy()
    row.insert(0, "timestamp", datetime.now(timezone.utc).isoformat())
    row["prediction"] = int(np.asarray(prediction).reshape(-1)[0])
    row["churn_probability"] = float(np.asarray(probability).reshape(-1)[0])
    row.to_csv(log_path, mode="a", header=not log_path.exists() or log_path.stat().st_size == 0, index=False)


def _normalise(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    frame.columns = frame.columns.astype(str).str.strip().str.lower().str.replace(" ", "_", regex=False)
    return frame


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must be a one-dimensional array of finite values between 0 and 1")
    if len(values) == 0:
        return values
    order = np.argsort(values)
    adjusted_sorted = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.clip(adjusted_sorted, 0, 1)
    return adjusted


def compare_data(reference: pd.DataFrame, current: pd.DataFrame, alpha: float = ALPHA) -> tuple[dict, pd.DataFrame]:
    """Compare shared model-input columns and return a summary plus feature results."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if reference.empty or current.empty:
        raise ValueError("Reference and current datasets must both contain rows")
    reference, current = _normalise(reference), _normalise(current)
    common = [c for c in reference.columns if c in current.columns and c not in METADATA_COLUMNS]
    if not common:
        raise ValueError("Reference and current datasets have no shared input feature columns")

    rows = []
    for feature in common:
        ref, cur = reference[feature].dropna(), current[feature].dropna()
        if len(ref) < 2 or len(cur) < 2:
            continue
        if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur):
            statistic, p_value = ks_2samp(ref.astype(float), cur.astype(float))
            method = "Kolmogorov-Smirnov"
            ref_mean, cur_mean = float(ref.mean()), float(cur.mean())
            ref_std, cur_std = float(ref.std()), float(cur.std())
        else:
            categories = sorted(set(ref.astype(str)) | set(cur.astype(str)))
            observed = np.vstack([
                ref.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy(),
                cur.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy(),
            ])
            statistic, p_value = (0.0, 1.0) if observed.shape[1] < 2 else chi2_contingency(observed)[:2]
            method, ref_mean, cur_mean, ref_std, cur_std = "Chi-square", None, None, None, None
        rows.append({"feature": feature, "method": method, "statistic": float(statistic), "p_value": float(p_value),
                     "reference_count": len(ref), "current_count": len(cur), "reference_mean": ref_mean,
                     "current_mean": cur_mean, "reference_std": ref_std, "current_std": cur_std})
    if not rows:
        raise InsufficientDataError(
            "No shared features had at least two non-null observations in both datasets"
        )
    details = pd.DataFrame(rows)
    details["adjusted_p_value"] = _benjamini_hochberg(details["p_value"].to_numpy())
    details["drift_detected"] = details["adjusted_p_value"] < alpha
    details = details.sort_values(["drift_detected", "adjusted_p_value"], ascending=[False, True]).reset_index(drop=True)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": len(reference), "current_rows": len(current),
        "features_tested": len(details), "drifted_features": int(details["drift_detected"].sum()),
        "drift_detected": bool(details["drift_detected"].any()), "significance_level": alpha,
        "method_note": "Numeric features: two-sample Kolmogorov-Smirnov test. Categorical features: chi-square test. P-values adjusted using Benjamini-Hochberg.",
    }
    return summary, details


def write_report(summary: dict, details: pd.DataFrame, report_dir: Path = REPORT_DIR) -> None:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "features": details.replace({np.nan: None}).to_dict(orient="records")}
    (report_dir / "drift_report.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    details.to_csv(report_dir / "drift_feature_results.csv", index=False)
    details.to_csv(report_dir / "data_drift_report.csv", index=False)
    status = "DRIFT DETECTED" if summary["drift_detected"] else "NO SIGNIFICANT DRIFT DETECTED"
    rows = "".join(f"<tr><td>{r.feature}</td><td>{r.method}</td><td>{'DRIFT' if r.drift_detected else 'PASS'}</td><td>{r.adjusted_p_value:.6f}</td></tr>" for r in details.itertuples())
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>Subscription Churn Data Drift</title></head><body><h1>Subscription Churn Data Drift Report</h1><h2>{status}</h2><p>Reference rows: {summary['reference_rows']} · Current rows: {summary['current_rows']} · Drifted features: {summary['drifted_features']} / {summary['features_tested']}</p><table><tr><th>Feature</th><th>Method</th><th>Status</th><th>Adjusted p-value</th></tr>{rows}</table></body></html>"
    (report_dir / "drift_report.html").write_text(html, encoding="utf-8")
    (report_dir / "drift_alert.md").write_text(f"# Data drift status: {status}\n\n- Generated: {summary['generated_at']}\n- Reference rows: {summary['reference_rows']}\n- Current rows: {summary['current_rows']}\n- Features tested: {summary['features_tested']}\n- Drifted features: {summary['drifted_features']}\n- Significance level: {summary['significance_level']}\n\n{summary['method_note']}\n", encoding="utf-8")


def generate_sample_data(
    reference_path: Path = REFERENCE_PATH,
    output_path: Path = SAMPLE_CURRENT_PATH,
    simulate_drift: bool = False,
) -> Path:
    reference_path, output_path = Path(reference_path), Path(output_path)
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference training data not found: {reference_path}")
    sample = pd.read_csv(reference_path)
    if sample.empty:
        raise ValueError(f"Reference training data is empty: {reference_path}")

    if simulate_drift:
        numeric_features = [
            column
            for column in sample.select_dtypes(include=np.number).columns
            if column not in METADATA_COLUMNS and sample[column].nunique(dropna=True) > 2
        ]
        if not numeric_features:
            raise ValueError("Cannot simulate drift without a continuous numeric feature")
        feature = numeric_features[0]
        shift = max(float(sample[feature].std()), 1.0) * 5
        sample[feature] = sample[feature] + shift

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False)
    return output_path


def run_drift(current_path: Path, reference_path: Path = REFERENCE_PATH, alpha: float = ALPHA) -> tuple[dict, pd.DataFrame]:
    current_path, reference_path = Path(current_path), Path(reference_path)
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference training data not found: {reference_path}. Run `dvc repro` first.")
    if not current_path.exists():
        raise FileNotFoundError(f"Current data file not found: {current_path}")
    summary, details = compare_data(pd.read_csv(reference_path), pd.read_csv(current_path), alpha)
    write_report(summary, details)
    return summary, details


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Load logged prediction inputs, returning an empty frame if absent."""
    log_path = Path(log_path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(log_path, on_bad_lines="skip")


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor subscription-churn input drift")
    parser.add_argument("--current")
    parser.add_argument("--reference")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--generate-sample-data", action="store_true")
    parser.add_argument("--simulate-drift", action="store_true")
    args = parser.parse_args()
    if args.simulate_drift and not args.generate_sample_data:
        parser.error("--simulate-drift requires --generate-sample-data")

    reference_path = Path(args.reference) if args.reference else REFERENCE_PATH
    if args.generate_sample_data:
        current_path = Path(args.current) if args.current else SAMPLE_CURRENT_PATH
        generate_sample_data(reference_path, current_path, args.simulate_drift)
    else:
        current_path = Path(args.current) if args.current else INFERENCE_LOG_PATH

    summary, _ = run_drift(current_path, reference_path, args.alpha)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
