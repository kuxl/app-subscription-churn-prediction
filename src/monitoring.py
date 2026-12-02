"""Backward-compatible import surface for :mod:`src.monitor_drift`."""

from src.monitor_drift import *
from src.monitor_drift import INFERENCE_LOG_PATH, REFERENCE_PATH, REPORT_DIR, compare_data, run_drift, write_report

REFERENCE_DATA_PATH = REFERENCE_PATH
REPORTS_DIR = REPORT_DIR


def detect_drift():
    """Run drift detection against the accumulated app prediction inputs."""
    summary, details = run_drift(INFERENCE_LOG_PATH, REFERENCE_PATH)
    return details
