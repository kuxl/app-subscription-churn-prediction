import pandas as pd
import joblib


def feature_engineering(data):

    data = data.copy()

    data["spend_per_hour"] = data["monthly_spend"] / (data["usage_hours_last_month"] + 1)

    data["total_spend"] = data["monthly_spend"] * data["tenure_months"]

    data["usage_per_tenure"] = data["usage_hours_last_month"] / (data["tenure_months"] + 1)

    return data


def preprocess_data(data):

    data = data.copy()

    data.columns = data.columns.str.strip().str.lower()

    data = feature_engineering(data)

    selected_features = joblib.load("models/selected_features.pkl")

    data = data[selected_features]

    return data
