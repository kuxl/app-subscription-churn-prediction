import pandas as pd
import os
import joblib
from contextlib import nullcontext
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
from preprocessing import preprocess_data


def train_model():

    # Load training data
    train_data = pd.read_csv("data/processed/train.csv")

    X_train = train_data.drop(columns=["churn_next_month"])
    y_train = train_data["churn_next_month"]

    # Select and prepare features
    X_train = preprocess_data(X_train)

    numerical_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()

    # Preprocessing for the selected features
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numerical_features),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), categorical_features)
        ]
    )

    # Initialize optimized model
    classifier = GradientBoostingClassifier(
        n_estimators=294,
        learning_rate=0.0417228880033013,
        max_depth=2,
        min_samples_split=12,
        min_samples_leaf=17,
        subsample=0.63191146901801,
        max_features=0.6690115787316022,
        random_state=42
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", classifier)
    ])

    # Configure MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("App Subscription Churn Prediction")

    run_context = (
        mlflow.start_run(run_name="Gradient Boosting - Training Script")
        if tracking_uri
        else nullcontext()
    )
    with run_context:

        model.fit(X_train, y_train)

        if tracking_uri:
            mlflow.log_params(classifier.get_params())
            mlflow.log_param("training_samples", X_train.shape[0])
            mlflow.log_param("selected_features", X_train.shape[1])
            mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=X_train.head(5),
                serialization_format="cloudpickle"
            )
            mlflow.set_tag("sprint", "Sprint 4")

        joblib.dump(model, "models/model.pkl")

    print("Model trained and saved successfully.")


if __name__ == "__main__":
    train_model()
