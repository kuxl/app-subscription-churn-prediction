import os
import pandas as pd
from datetime import datetime


def log_prediction(data, prediction, probability):

    log_data = data.copy()

    log_data["timestamp"] = datetime.now().isoformat()
    log_data["prediction"] = prediction
    log_data["churn_probability"] = probability

    file_path = "logs/predictions.csv"

    os.makedirs("logs", exist_ok=True)

    log_data.to_csv(
        file_path,
        mode="a",
        header=not os.path.exists(file_path),
        index=False
    )
