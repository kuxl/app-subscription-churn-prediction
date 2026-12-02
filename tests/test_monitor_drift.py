import pandas as pd
import pytest

from src.monitor_drift import InsufficientDataError, compare_data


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