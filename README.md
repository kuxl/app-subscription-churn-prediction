# 🚀 App Subscription Churn Prediction | End-to-End ML & MLOps System

**Python | Scikit-learn | XGBoost | LightGBM | Optuna | MLflow | DVC | Streamlit | Docker | GitHub Actions**

An end-to-end Machine Learning and MLOps system designed to predict whether an app subscriber is likely to cancel their subscription in the following month.

Built using 284,000 customer records, the project demonstrates the complete ML lifecycle, including data preprocessing, exploratory analysis, feature engineering, model optimization, feature selection, deployment, experiment tracking, data version control, and production data drift monitoring.

## 🏛️ System Architecture

```text
Raw Customer Dataset
        |
        v
Data Ingestion & Validation
        |
        v
Data Cleaning & EDA
        |
        v
Feature Engineering
        |
        v
Train-Test Split & Preprocessing
        |
        v
Multi-Model Training & Cross-Validation
        |
        v
Optuna Hyperparameter Optimization
        |
        v
Feature Selection & Model Evaluation
        |
        v
Model Serialization
        |
        v
Streamlit Prediction Application
        |
        v
Prediction Logging
        |
        v
Data Drift Monitoring
        |
        v
Automated Alerts & Conditional Retraining
```

**Supporting Infrastructure:** MLflow for experiment tracking, DVC for pipeline reproducibility, Docker for containerization, and GitHub Actions for CI/CD automation.

## ⚡ Core Project Capabilities

### 1. Data Engineering & Preprocessing

- Processed 284,000 customer records and removed 4,000 duplicates.
- Performed missing-value analysis, categorical standardization, and EDA.
- Engineered three behavioural features: `spend_per_hour`, `total_spend`, and `usage_per_tenure`.
- Implemented median and mode imputation, One-Hot Encoding, and Robust Scaling.
- Used ColumnTransformer and stratified train-test splitting.
- Applied training-only fitting to preprocessing transformations.

**Dataset Split:**

| Dataset | Records |
|---|---:|
| Training | 224,000 |
| Testing | 56,000 |
| Total | 280,000 |

The target variable is almost perfectly balanced, so no class imbalance handling was required.

### 2. Multi-Model Development & Optimization

Six classification algorithms were benchmarked using stratified 5-fold cross-validation:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

A Dummy Classifier was used as an additional baseline.

ROC-AUC was selected as the primary evaluation metric.

**Baseline Model Comparison**

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Gradient Boosting | 72.62% | 0.8051 |
| LightGBM | 72.60% | 0.8048 |
| XGBoost | 72.16% | 0.7997 |
| Logistic Regression | 71.99% | 0.7967 |
| Random Forest | 71.71% | 0.7914 |
| Decision Tree | 63.18% | 0.6318 |

Optuna with the Tree-structured Parzen Estimator (TPE) was used to optimize Gradient Boosting and LightGBM.

**Optimization Configuration:**

- 30 trials per model.
- Stratified 5-fold cross-validation.
- ROC-AUC optimization objective.
- 30,000-record training sample.
- MLflow experiment tracking.

| Model | Baseline ROC-AUC | Optimized ROC-AUC |
|---|---:|---:|
| Gradient Boosting | 0.8051 | 0.8052 |
| LightGBM | 0.8048 | 0.8052 |

Gradient Boosting was selected as the final model based on its marginal performance advantage.

### 3. Feature Selection & Model Evaluation

Feature importance from the optimized Gradient Boosting classifier was used to identify influential customer attributes. One-hot encoded importance scores were aggregated by original feature.

A threshold of 0.01 was applied.

<badge color="success">60% feature reduction</badge>

| Parameter | Result |
|---|---:|
| Original Features | 15 |
| Selected Features | 6 |
| Removed Features | 9 |
| Feature Reduction | 60% |

**Selected Features:**

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | auto_renew | 0.364198 |
| 2 | support_contacted | 0.205312 |
| 3 | plan_name | 0.180286 |
| 4 | tenure_months | 0.168574 |
| 5 | billing_cycle | 0.061275 |
| 6 | usage_hours_last_month | 0.013965 |

The three most influential features contribute approximately 74.98% of total feature importance.

**Final Model: Gradient Boosting Classifier**

| Metric | Cross-Validation | Test |
|---|---:|---:|
| Accuracy | 72.64% | 72.36% |
| Precision | 73.67% | 73.26% |
| Recall | 70.45% | 70.43% |
| F1-Score | 72.02% | 71.82% |
| ROC-AUC | 80.41% | 80.24% |
| Average Precision | 80.86% | 80.57% |

The final model and selected feature list are serialized using Joblib.

```text
models/
├── model.pkl
└── selected_features.pkl
```

### 4. Production Streamlit Application

An interactive Streamlit application provides real-time subscription churn predictions.

**Application Features:**

- Customer subscription input.
- Churn and non-churn prediction.
- Estimated churn probability.
- Prediction history.
- Model information.
- Feature-level data drift analysis.
- Monitoring reports.

The application has been tested locally and includes Docker deployment configuration.

### 5. MLflow & DVC Integration

**MLflow — Experiment Tracking**

Tracks model configurations, hyperparameters, cross-validation metrics, Optuna trials, evaluation results, and model artifacts.

Launch the tracking server:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

Dashboard: `http://127.0.0.1:5000`

**DVC — Pipeline Reproducibility**

The five-stage pipeline covers:

1. Data ingestion.
2. Data preprocessing.
3. Feature selection.
4. Model building.
5. Model evaluation.

```bash
dvc repro
dvc metrics show
```

The raw dataset is tracked through Git, while DVC manages pipeline dependencies, generated outputs, and metrics.

### 6. Production Logging & Data Drift Monitoring

Every application prediction is recorded in:

```text
data/monitoring/inference_logs.csv
```

Logged information includes timestamps, customer input features, predicted classes, and churn probabilities.

The monitoring module compares incoming application data against the training reference distribution.

**Statistical Monitoring:**

| Parameter | Configuration |
|---|---|
| Numerical Test | Kolmogorov-Smirnov |
| Categorical Test | Chi-Square |
| Significance Level | 0.05 |
| Multiple Testing Correction | Benjamini-Hochberg |
| Monitored Features | 6 |
| Dataset Drift Threshold | 50% |

A feature is flagged when its adjusted p-value is below 0.05. Dataset-level drift is triggered when at least 50% of monitored features are flagged.

**Generated Reports:**

- `data_drift_report.csv`
- `drift_feature_results.csv`
- `drift_report.json`
- `drift_report.html`
- `drift_alert.md`

Optional webhook notifications are supported through `ALERT_WEBHOOK_URL`.

### 7. CI/CD & Continuous Training

GitHub Actions automates testing, pipeline validation, model quality checks, and Docker verification.

**Continuous Integration:**

- Automated Pytest execution.
- DVC pipeline reproduction.
- Model quality validation.
- Docker image building.
- Container smoke testing.
- Optional Docker Hub publishing.

**Quality Gates:**

| Check | Requirement |
|---|---|
| Minimum Test Accuracy | 70% |
| Train-Test Accuracy Gap | Below 5 percentage points |
| Automated Tests | Must pass |
| DVC Pipeline | Must reproduce |
| Docker Smoke Test | Must pass |

**Continuous Training:**

The scheduled workflow monitors incoming data distributions and conditionally initiates model retraining when the drift threshold is exceeded.

It also supports manual execution, drift simulation, quality validation, and monitoring report uploads.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Optimization | Optuna |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Application | Streamlit |
| Statistical Monitoring | SciPy |
| Serialization | Joblib |
| Testing | Pytest |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Version Control | Git, GitHub |

## 📁 Repository Structure

```text
app-subscription-churn-prediction/
│
├── .dvc/
├── .github/
│   └── workflows/
│       ├── ci-cd.yml
│       └── scheduled_drift_check.yaml
│
├── .streamlit/
├── data/
│   ├── raw/
│   ├── ingested/
│   ├── processed/
│   ├── reference/
│   └── monitoring/
│
├── models/
│   ├── model.pkl
│   └── selected_features.pkl
│
├── reports/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── optimization_comparison.csv
│   ├── feature_importance.csv
│   ├── feature_selection_comparison.csv
│   ├── final_model_evaluation.csv
│   ├── validation_test_comparison.csv
│   ├── data_drift_report.csv
│   ├── drift_feature_results.csv
│   ├── drift_report.html
│   ├── drift_report.json
│   └── drift_alert.md
│
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── model_evaluation.py
│   ├── predict.py
│   ├── logger.py
│   ├── monitoring.py
│   └── monitor_drift.py
│
├── app.py
├── Dockerfile
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
├── requirements-dev.txt
├── .dockerignore
├── .dvcignore
├── .gitignore
└── README.md
```

## 🚀 Installation & Execution

**1. Clone the repository**

```bash
git clone https://github.com/kuxl/app-subscription-churn-prediction.git
cd app-subscription-churn-prediction
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements-dev.txt
```

**4. Reproduce the ML pipeline**

```bash
dvc repro
dvc metrics show
```

**5. Launch the Streamlit application**

```bash
python -m streamlit run app.py
```

Access: `http://localhost:8501`

**6. Run data drift monitoring**

```bash
python src/monitor_drift.py
```

Simulate drift:

```bash
python src/monitor_drift.py --generate-sample-data --simulate-drift
```

## 🐳 Docker Deployment

Build the image:

```bash
docker build -t app-subscription-churn:latest .
```

Run the container:

```bash
docker run -d -p 8501:8501 --name churn-app app-subscription-churn:latest
```

Access the application at `http://localhost:8501`.

For persistent monitoring, mount `data/monitoring` as read-write and `data/processed` as read-only.

## ☁️ Cloud Deployment

The application supports deployment through:

- **Streamlit Community Cloud:** Direct deployment from the GitHub repository.
- **Render:** Docker-based web service deployment.
- **AWS EC2:** Container hosting.
- **AWS App Runner / ECS:** Managed container deployment.
- **Amazon S3:** Optional DVC remote storage.

A synthetic reference dataset is included at `data/reference/drift_reference.csv` for hosted drift monitoring when the processed training dataset is unavailable.

## 📊 Key Business Findings

- Customers without auto-renewal show a 79.9% churn rate, compared with 41.6% for customers with auto-renewal.
- Customers who contacted support show a 68.8% churn rate, compared with 42.7% for those who did not.
- Basic plan subscribers have the highest churn rate at 63.6%, while Premium subscribers have the lowest at 33.6%.
- Monthly subscribers show higher churn (55.0%) than quarterly (41.9%) and annual subscribers (41.7%).
- Customer tenure has a negative correlation of -0.18 with churn.
- Auto-renewal, support interaction, and subscription plan contribute approximately 74.98% of feature importance.

## ⚠️ Limitations

- The final model achieves a moderate test ROC-AUC of 80.24%.
- Predicted probabilities have not been calibrated.
- Hyperparameter optimization used a 30,000-record sample.
- Feature selection before subsequent cross-validation may introduce optimistic validation estimates.
- Exploratory analysis was performed before the train-test split.
- Drift detection does not independently measure predictive performance degradation.
- Actual churn outcomes are required for performance monitoring.
- The synthetic drift reference does not preserve real customer-level feature relationships.

## 🏁 Conclusion

The App Subscription Churn Prediction System demonstrates an end-to-end machine learning workflow that extends beyond model development into deployment, reproducibility, and production monitoring.

The final Gradient Boosting classifier achieved **72.36% test accuracy and 80.24% ROC-AUC**, with a 60% reduction in input features.

By integrating Streamlit, MLflow, DVC, Docker, and GitHub Actions, the project demonstrates practical implementation of a reproducible and maintainable machine learning application.

## 📜 Disclaimer

This project was developed for educational and research purposes. It is not intended for real-world customer retention decisions without additional validation and business assessment.

**GitHub Repository:** https://github.com/kuxl/app-subscription-churn-prediction

**Live Application:** https://app-subscription-churn-prediction-brtctculsowcxp3ynwwixn.streamlit.app/
