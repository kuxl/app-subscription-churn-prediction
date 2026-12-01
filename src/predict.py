import pandas as pd
import joblib
import importlib
import sys
import types
from src.preprocessing import preprocess_data


def _load_model():
    """Load the model across scikit-learn minor-version private-module changes."""
    # Models trained with scikit-learn 1.7 can refer to the Cython loss module
    # as ``_loss`` during unpickling.  Newer versions expose it below the
    # sklearn package, so provide the legacy import name for this load only.
    if "_loss" not in sys.modules:
        legacy_loss = types.ModuleType("_loss")
        for module_name in ("sklearn._loss.loss", "sklearn._loss._loss"):
            module = importlib.import_module(module_name)
            legacy_loss.__dict__.update(module.__dict__)
        sys.modules["_loss"] = legacy_loss
    model = joblib.load("models/model.pkl")

    # ``SimpleImputer`` renamed this fitted attribute after the model was
    # created.  Its value is unchanged, so populate the newer name when
    # loading the older artifact.
    for transformer in model.named_steps["preprocessor"].transformers_:
        estimator = transformer[1]
        estimators = getattr(estimator, "named_steps", {"_": estimator})
        for fitted in estimators.values():
            if hasattr(fitted, "_fit_dtype") and not hasattr(fitted, "_fill_dtype"):
                fitted._fill_dtype = fitted._fit_dtype

    return model


def predict(data):

    model = _load_model()

    processed_data = preprocess_data(data)

    prediction = model.predict(processed_data)

    probability = model.predict_proba(processed_data)[:, 1]

    return prediction, probability


if __name__ == "__main__":

    data = pd.read_csv("data/processed/test.csv").drop(columns=["churn_next_month"]).head(5)

    prediction, probability = predict(data)

    print("Predictions:", prediction)
    print("Churn Probabilities:", probability)
