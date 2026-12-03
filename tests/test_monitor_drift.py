import pandas as pd
import pytest

from src.monitor_drift import InsufficientDataError, compare_data, generate_sample_data, resolve_reference_path


def test_compare_data_requires_two_non_null_values_per_shared_feature():
    reference = pd.DataFrame({"monthly_spend": [5.0, 7.0, 9.0]})
    current = pd.DataFrame({"monthly_spend": [10.0]})

    with pytest.raises(InsufficientDataError, match="at least two non-null"):
        compare_data(reference, current)


def test_compare_data_returns_drift_details_when_sample_is_sufficient():
    reference = pd.DataFrame({"monthly_spend": [5.0, 7.0, 9.0]})
    current = pd.DataFrame({"monthly_spend": [10.0, 12.0]})

    summary, details = compare_data(reference, current)

    assert summary["features_tested"] == 1
    assert details.loc[0, "feature"] == "monthly_spend"


def test_reference_path_falls_back_to_bundled_baseline(tmp_path):
    baseline = tmp_path / "data" / "reference" / "drift_reference.csv"
    baseline.parent.mkdir(parents=True)
    baseline.touch()

    assert resolve_reference_path(tmp_path) == baseline


def test_processed_training_data_takes_precedence_over_bundled_baseline(tmp_path):
    training_data = tmp_path / "data" / "processed" / "train.csv"
    baseline = tmp_path / "data" / "reference" / "drift_reference.csv"
    training_data.parent.mkdir(parents=True)
    baseline.parent.mkdir(parents=True)
    training_data.touch()
    baseline.touch()

    assert resolve_reference_path(tmp_path) == training_data


def test_bundled_reference_detects_a_shifted_numeric_feature():
    from pathlib import Path

    reference = pd.read_csv(Path("data/reference/drift_reference.csv"))
    current = reference.copy()
    current["monthly_spend"] += 50

    _, details = compare_data(reference, current)

    spend_result = details.set_index("feature").loc["monthly_spend"]
    assert spend_result["drift_detected"]


def test_generate_sample_data_can_simulate_drift_without_touching_reference(tmp_path):
    reference_path = tmp_path / "reference.csv"
    output_path = tmp_path / "monitoring" / "sample.csv"
    reference = pd.DataFrame({"monthly_spend": [10.0, 20.0, 30.0, 40.0]})
    reference.to_csv(reference_path, index=False)

    generated_path = generate_sample_data(reference_path, output_path, simulate_drift=True)

    summary, _ = compare_data(reference, pd.read_csv(generated_path))
    assert summary["drift_detected"]
    pd.testing.assert_frame_equal(pd.read_csv(reference_path), reference)


def test_generate_sample_data_without_drift_matches_reference(tmp_path):
    reference_path = tmp_path / "reference.csv"
    output_path = tmp_path / "sample.csv"
    reference = pd.DataFrame({"monthly_spend": [10.0, 20.0, 30.0, 40.0]})
    reference.to_csv(reference_path, index=False)

    generated_path = generate_sample_data(reference_path, output_path)

    summary, _ = compare_data(reference, pd.read_csv(generated_path))
    assert not summary["drift_detected"]