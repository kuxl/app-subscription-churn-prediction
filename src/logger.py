import pandas as pd
from src.monitor_drift import log_inference


def log_prediction(data, prediction, probability):
    """Backward-compatible app logger using the sample's monitoring log format."""
    log_inference(data, prediction, probability)
