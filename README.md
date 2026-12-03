# App Subscription Churn Prediction System

An end-to-end Machine Learning and MLOps project designed to predict whether an app subscriber will cancel the subscription in the following month using plan details, billing information, customer behaviour and usage history.

The project covers the complete machine learning lifecycle, including data preprocessing, exploratory data analysis, feature engineering, model development, hyperparameter optimization, feature selection, application development, experiment tracking, data version control and model monitoring.

## 1. Problem Statement

Subscription cancellations directly reduce the recurring revenue of an app business. Identifying customers with a higher likelihood of cancelling can support customer retention and churn management.

This project develops a binary classification model that predicts whether a customer is likely to cancel the app subscription in the following month.

## 2. Project Objectives

- Understand customer subscription characteristics and usage behaviour.
- Perform exploratory data analysis and identify important churn indicators.
- Develop meaningful features using plan, spend and usage data.
- Train and compare multiple machine learning classification models.
- Verify the target class distribution to decide whether class imbalance handling is required.
- Optimize model performance through hyperparameter tuning.
- Identify the most influential features through feature selection.
- Develop an interactive prediction application using Streamlit.
- Track machine learning experiments using MLflow.
- Implement data version control using DVC.
- Monitor incoming data distributions through data drift detection.

## 3. Dataset Description

The dataset contains 284,000 customer records with 13 original columns, including plan information, billing information, customer behaviour, usage information and the target variable.

| Feature | Description |
|---|---|
| plan_name | Subscription plan (Basic, Standard, Premium, Family, Student) |
| billing_cycle | Billing frequency (Monthly, Quarterly, Annual) |
| signup_channel | Channel used to sign up |
| device_os | Operating system of the customer device |
| country_code | Customer country |
| auto_renew | Whether auto renewal is enabled |
| support_contacted | Whether the customer contacted support |
| discount_type | Discount applied to the subscription |
| add_on_pack | Add-on pack purchased |
| monthly_spend | Monthly amount spent |
| tenure_months | Number of months since subscription |
| usage_hours_last_month | App usage hours in the last month |
| churn_next_month | Subscription cancellation status |

### Target Variable

| Class | Description | Records | Percentage |
|---|---|---:|---:|
| 0 | Stays | 142,005 | 50.00% |
| 1 | Churns | 141,995 | 50.00% |

The target classes are almost perfectly balanced, so no class imbalance handling was required.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | VS Code, Jupyter Notebook |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow |
| Data Version Control | DVC |
| Model Serialization | Joblib |
| Application Development | Streamlit |
| Statistical Monitoring | SciPy |
| Version Control | Git, GitHub |

## 5. Project Architecture

```text
Raw Dataset
     |
     v
Data Cleaning and Exploratory Data Analysis
     |
     v
Train-Test Split
     |
     v
Feature Engineering and Preprocessing
     |
     v
Model Training and Cross-Validation
     |
     v
Model Comparison
     |
     v
Hyperparameter Optimization
     |
     v
Feature Selection
     |
     v
Final Model Evaluation
     |
     v
Model Serialization
     |
     v
Streamlit Application
     |
     v
Prediction Logging
     |
     v
Data Drift Monitoring
```

MLflow, DVC and Git support experiment tracking, data versioning and source code management throughout the project lifecycle.

## 6. Project Structure

```text
app-subscription-churn-prediction/
│
├── .dvc/                         # DVC configuration
├── .github/
│   └── workflows/                # CI/CD and scheduled drift checks
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── raw/                      # Versioned source dataset
│   ├── ingested/                 # Ingestion output
│   ├── processed/                # Train/test datasets
│   ├── reference/                # Synthetic drift-monitor baseline
│   └── monitoring/               # Inference logs
│
├── models/
│   ├── model.pkl
│   └── selected_features.pkl
│
├── reports/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── shortlisted_models.csv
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
│   ├── logger.py
│   ├── model_evaluation.py
│   ├── monitor_drift.py
│   ├── monitoring.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── app.py
├── Dockerfile
├── dvc.lock
├── dvc.yaml
├── params.yaml
├── requirements.txt
├── requirements-dev.txt
├── .dockerignore
├── .dvcignore
├── .gitignore
└── README.md
```

Runtime logs (`logs/`), local datasets, virtual environments, MLflow state and other generated artifacts may exist locally but are excluded from this source layout where appropriate.

## 7. Project Methodology

The project follows a structured four-sprint development methodology.

### Sprint 1 — Data Understanding and Preprocessing

The first sprint focuses on understanding the dataset, identifying data quality issues and preparing the data for machine learning.

#### Data Cleaning

- Inspected dataset dimensions, data types and statistical summaries.
- Standardized column names and categorical values.
- Checked for missing values and duplicate records.
- Removed 4,000 duplicate records (284,000 to 280,000 records).
- Renamed the "None" category in `discount_type` and `add_on_pack` to "No Discount" and "No Add-on" so that it is not confused with a missing value.
- Identified missing values in `discount_type` (11,457) and `usage_hours_last_month` (14,303).
- Retained valid extreme observations.

Missing values are handled inside the preprocessing pipeline, so the fill values are learned from the training data only.

#### Exploratory Data Analysis

- Univariate analysis.
- Bivariate analysis.
- Target variable distribution analysis.
- Numerical and categorical feature analysis.
- Correlation analysis.
- Skewness analysis.
- Outlier detection.
- Plan and auto-renew behaviour analysis.

#### Feature Engineering

Three additional features were created to capture customer spending and usage behaviour.

| Engineered Feature | Description |
|---|---|
| spend_per_hour | Monthly spend divided by usage hours plus one |
| total_spend | Monthly spend multiplied by tenure months |
| usage_per_tenure | Usage hours divided by tenure months plus one |

#### Data Preprocessing

- Median imputation for numerical features.
- Most frequent imputation for categorical features.
- One-Hot Encoding for categorical features.
- Robust Scaling for models requiring numerical scaling.
- ColumnTransformer for preprocessing.
- Stratified train-test splitting.
- Training-only fitting of preprocessing transformations.

#### Train-Test Split

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 224,000 | 80% |
| Testing | 56,000 | 20% |
| Total | 280,000 | 100% |

The processed datasets were saved and tracked using DVC.

### Sprint 2 — Model Building and Evaluation

The second sprint focuses on training, evaluating and comparing machine learning models.

#### Models Implemented

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

#### Evaluation Strategy

Stratified 5-fold cross-validation was used to evaluate model performance on the training dataset.

The following evaluation metrics were considered:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Average Precision

ROC-AUC was selected as the primary model comparison metric because it does not depend on a classification threshold.

#### Baseline Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.7262 | 0.7280 | 0.7224 | 0.7251 | 0.8051 | 0.8103 |
| LightGBM | 0.7260 | 0.7347 | 0.7076 | 0.7209 | 0.8048 | 0.8101 |
| XGBoost | 0.7216 | 0.7324 | 0.6984 | 0.7150 | 0.7997 | 0.8045 |
| Logistic Regression | 0.7199 | 0.7314 | 0.6949 | 0.7127 | 0.7967 | 0.8028 |
| Random Forest | 0.7171 | 0.7267 | 0.6959 | 0.7110 | 0.7914 | 0.7932 |
| Decision Tree | 0.6318 | 0.6317 | 0.6319 | 0.6318 | 0.6318 | 0.5832 |

The Dummy Classifier benchmark achieved an accuracy of 0.5000 and a ROC-AUC of 0.5000.

A total of 6 classification models were evaluated, excluding the Dummy Classifier benchmark.

All model configurations, parameters and evaluation metrics were tracked using MLflow.

### Sprint 3 — Model Optimization and Feature Selection

The third sprint focuses on improving model performance through hyperparameter optimization and feature selection.

#### Hyperparameter Optimization

Optuna was used to optimize the Gradient Boosting and LightGBM classifiers.

- Optimization algorithm: Tree-structured Parzen Estimator (TPE)
- Objective metric: ROC-AUC
- Cross-validation: Stratified 5-fold
- Optimization trials: 30 per model
- Tuning data: random sample of 30,000 training records
- Experiment tracking: MLflow

#### Optimization Results

The optimized models were evaluated on the full training dataset using stratified 5-fold cross-validation.

| Model | Baseline ROC-AUC | Optimized ROC-AUC |
|---|---:|---:|
| Gradient Boosting | 0.8051 | 0.8052 |
| LightGBM | 0.8048 | 0.8052 |

Gradient Boosting was selected as the final model based on its optimized ROC-AUC score. The two optimized models performed almost identically, so the difference is negligible.

#### Best Hyperparameters

| Hyperparameter | Value |
|---|---:|
| n_estimators | 294 |
| learning_rate | 0.041722888 |
| max_depth | 2 |
| min_samples_split | 12 |
| min_samples_leaf | 17 |
| subsample | 0.631911469 |
| max_features | 0.6690115787 |
| random_state | 42 |

#### Feature Selection

Feature importance scores generated by the optimized Gradient Boosting classifier were used to identify influential features. The importance of the one-hot encoded columns was added up so that every original feature has one score.

Features with importance scores greater than or equal to 0.01 were selected.

| Parameter | Result |
|---|---:|
| Original features after feature engineering | 15 |
| Selected features | 6 |
| Removed features | 9 |
| Feature reduction | 60.00% |

#### Selected Features

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | auto_renew | 0.364198 |
| 2 | support_contacted | 0.205312 |
| 3 | plan_name | 0.180286 |
| 4 | tenure_months | 0.168574 |
| 5 | billing_cycle | 0.061275 |
| 6 | usage_hours_last_month | 0.013965 |

Removed features: `add_on_pack`, `total_spend`, `usage_per_tenure`, `spend_per_hour`, `monthly_spend`, `signup_channel`, `device_os`, `country_code`, `discount_type`.

The three most influential features (`auto_renew`, `support_contacted`, `plan_name`) account for approximately 74.98% of the model's feature importance.

#### Feature Selection Results

| Metric | All Features | Selected Features |
|---|---:|---:|
| Accuracy | 0.7266 | 0.7264 |
| Precision | 0.7279 | 0.7367 |
| Recall | 0.7239 | 0.7045 |
| F1-Score | 0.7258 | 0.7202 |
| ROC-AUC | 0.8052 | 0.8041 |
| Average Precision | 0.8104 | 0.8086 |
| Training ROC-AUC | 0.8056 | 0.8044 |
| Validation ROC-AUC | 0.8052 | 0.8041 |
| Train-Validation ROC-AUC Gap | 0.0004 | 0.0003 |

#### Final Model Performance

**Final Model: Gradient Boosting Classifier**

| Metric | Cross-Validation Score | Test Score |
|---|---:|---:|
| Accuracy | 72.64% | 72.36% |
| Precision | 73.67% | 73.26% |
| Recall | 70.45% | 70.43% |
| F1-Score | 72.02% | 71.82% |
| ROC-AUC | 80.41% | 80.24% |
| Average Precision | 80.86% | 80.57% |

The final model was evaluated on the held-out test dataset containing 56,000 customer records.

The test evaluation results are available in:

- `reports/final_model_evaluation.csv`
- `reports/validation_test_comparison.csv`

#### Model Serialization

The final trained model (preprocessing and classifier) and selected feature list were serialized using Joblib.

```text
models/model.pkl
models/selected_features.pkl
```

### Sprint 4 — Deployment and MLOps

The fourth sprint focuses on converting the trained machine learning model into a functional prediction application with reusable modules and monitoring capabilities.

#### Modular Implementation

| Module | Responsibility |
|---|---|
| preprocessing.py | Feature engineering and feature selection |
| train.py | Model training, experiment tracking and serialization |
| predict.py | Model loading and prediction |
| logger.py | Prediction logging |
| monitoring.py | Data drift detection |
| app.py | Streamlit user interface |

#### Streamlit Application

An interactive web application was developed using Streamlit.

The application accepts:

- Subscription plan and billing details
- Auto renewal and support contact status
- Discount type and add-on pack
- Signup channel, device and country
- Monthly spend, tenure and usage hours

The application generates:

- Churn or non-churn prediction
- Estimated churn probability
- Feature-level data drift report

The application has been deployed and tested locally.

## 8. Experiment Tracking with MLflow

MLflow was integrated into the model development workflow to track and compare machine learning experiments.

### Tracked Information

- Model names
- Model hyperparameters
- Cross-validation metrics
- Optimization trials
- Training dataset size
- Selected feature count
- Final model evaluation metrics
- Model artifacts

MLflow enables centralized experiment management and reproducibility.

## 9. Data Version Control with DVC

DVC defines the reproducible ingestion, preprocessing, feature-selection, model-building, and evaluation pipeline.

### Tracked Data

- The raw source CSV is tracked directly in Git, matching the sample project's setup.
- DVC records pipeline stage inputs, outputs, and metrics in `dvc.lock`.
- Processed datasets are generated locally by the pipeline and excluded from Git.

Run `dvc repro` from the repository root to reproduce the pipeline and `dvc metrics show` to inspect evaluation metrics. A DVC remote is not required because the raw CSV is available in the repository.

## 10. Prediction Logging

Every prediction generated through the Streamlit application is recorded in a local CSV file.

```text
data/monitoring/inference_logs.csv
```

### Logged Information

- Customer input features
- Prediction timestamp
- Predicted class
- Estimated churn probability

Inference logs are excluded from Git to prevent publishing customer-level input records.

## 11. Data Drift Monitoring

Data drift detection is implemented using the two-sample Kolmogorov-Smirnov (KS) test for numerical features and the Chi-Square test for categorical features. It follows the sample project's production-monitoring pattern: canonical inference logs, structured JSON output, a standalone HTML dashboard, a Markdown alert summary, and a dataset-level drift threshold.

The monitoring module compares every shared raw input feature in the training dataset with incoming logged prediction data. Target and prediction metadata columns are excluded.

| Parameter | Description |
|---|---|
| Reference Dataset | Training dataset |
| Production Dataset | Logged application inputs |
| Monitoring Method | Kolmogorov-Smirnov Test (numerical), Chi-Square Test (categorical) |
| Significance Level | 0.05 |
| Monitored Features | 6 |

A feature is flagged for potential drift when its Benjamini-Hochberg-adjusted p-value is less than 0.05. Dataset drift is flagged when at least 50% of tested features are flagged.

The monitoring results are displayed in the Streamlit application and saved to:

```text
reports/data_drift_report.csv
```

Additional generated reports are saved to `reports/drift_report.json`, `reports/drift_report.html`, `reports/drift_feature_results.csv`, and `reports/drift_alert.md`. The optional `ALERT_WEBHOOK_URL` environment variable can be used to send a webhook notification.

Data drift monitoring identifies potential changes in input distributions. Actual model performance monitoring requires observed customer churn outcomes.

## 12. Installation and Execution

### Prerequisites

- Python 3.10 or higher
- Git
- VS Code
- Access to the project datasets for training and drift monitoring

### Step 1: Create a Virtual Environment

```powershell
python -m venv venv
```

### Step 2: Activate the Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements-dev.txt
```

`requirements.txt` contains the app runtime dependencies. The development file adds the notebooks, training, experiment-tracking and DVC tools.

### Step 4: Start the MLflow Server

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

Open the MLflow dashboard in a browser:

```text
http://127.0.0.1:5000
```

### Step 5: Train the Model

Open a separate terminal from the project root.

The raw dataset is included at `data/raw/app_subscription_cancellation_dataset.csv`. From the project root, run the full ingestion, preprocessing, feature-selection, model-building, and evaluation pipeline:

```powershell
dvc repro
dvc metrics show
```

### Step 6: Run Predictions

Ensure the processed testing dataset and saved model artifacts are available.

```powershell
python -m src.predict
```

### Step 7: Launch the Streamlit Application

```powershell
python -m streamlit run app.py
```

Open the application in a browser:

```text
http://localhost:8501
```

For Docker deployments, mount `data/processed` read-only at `/app/data/processed` for the drift reference data, and mount `data/monitoring` read-write at `/app/data/monitoring` so prediction history persists across container restarts.

### Step 8: Run Data Drift Monitoring

Generate predictions through the Streamlit application, then compare the logged inputs with the training reference:

```powershell
python src/monitor_drift.py
```

To exercise the monitor with a synthetic baseline or simulate a shift, run:

```powershell
python src/monitor_drift.py --generate-sample-data
python src/monitor_drift.py --generate-sample-data --simulate-drift
```

The scheduled GitHub Actions workflow at `.github/workflows/scheduled_drift_check.yaml` checks for drift, conditionally runs `dvc repro`, validates the retrained model, and uploads drift reports. A manual run can simulate drift or force retraining.

### GitHub Actions CI/CD

The `.github/workflows/ci-cd.yml` workflow runs tests, reproduces the DVC pipeline, checks model quality, and smoke-tests the Docker image. Pull requests validate the image without publishing it. Pushes to `main` or a `v*` tag also publish `latest` and commit-SHA tags to Docker Hub when the `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` repository secrets are configured; otherwise, the image is built and tested without publishing.

The quality gate requires test accuracy of at least 0.70 and a train-test accuracy gap below 5 percentage points. Processed training data is excluded from Git, so hosted apps use the packaged synthetic marginal baseline for drift monitoring.

### Render deployment

`render.yaml` is not included. To deploy on Render, create a Docker web service from this repository and use the root `Dockerfile`.

The free service uses an ephemeral filesystem and may spin down when idle. Prediction logs will not persist across restarts. A synthetic marginal baseline is included in the image for drift checks; when available, local `data/processed/train.csv` takes precedence.

### Streamlit Community Cloud

In Streamlit Community Cloud, create an app from this repository's `main` branch with `app.py` as the entry point. The repository includes `data/reference/drift_reference.csv`, a synthetic marginal baseline generated independently per feature, so drift monitoring works without uploading a training file. If `data/processed/train.csv` is available locally, it takes precedence. Upload a current CSV in the Drift Monitor tab, or make predictions and check the logged prediction traffic.

## 13. Key Findings

- Auto renewal is the strongest predictor of churn in the selected model. Customers without auto renewal churn at 79.9% compared with 41.6% for customers with auto renewal.
- Customers who contacted support churn at 68.8% compared with 42.7% for customers who did not.
- The Basic plan has the highest churn rate (63.6%) and the Premium plan has the lowest (33.6%).
- Monthly billing customers churn more (55.0%) than quarterly (41.9%) and annual (41.7%) customers.
- Newer customers are more likely to churn, as tenure has a negative correlation of -0.18 with churn.
- Signup channel, device, country and discount type show almost no relationship with churn.
- Gradient Boosting and LightGBM performed almost identically after optimization (ROC-AUC of about 0.805), and Gradient Boosting was selected by a negligible margin.
- Feature selection reduced the number of input features by 60.00% while maintaining comparable validation performance.
- Experiment tracking and data version control improved the organization and reproducibility of the machine learning workflow.

## 14. Project Limitations

- The final model achieves a moderate ROC-AUC of 80.24%, indicating that the available features explain only part of the churn behaviour.
- The model's estimated probabilities have not been calibrated.
- Hyperparameter optimization was performed on a sample of 30,000 training records.
- Optimization improved the cross-validation ROC-AUC only marginally over the default models.
- Feature selection was performed before its subsequent cross-validation evaluation, which may introduce optimistic validation estimates.
- Exploratory analysis was performed before the train-test split.
- Missing values in `discount_type` and `usage_hours_last_month` were imputed, which may not reflect the true customer behaviour.
- Data drift results require sufficiently large and representative incoming data samples.
- Actual model performance monitoring requires observed churn outcomes.
- The raw dataset is stored in Git rather than a DVC remote, so repository size includes the source CSV.

## 15. Conclusion

This project demonstrates an end-to-end machine learning workflow for app subscription churn prediction, integrating data preprocessing, exploratory data analysis, feature engineering, classification models, hyperparameter optimization, feature selection, application development and MLOps practices.

The final Gradient Boosting model was integrated into a Streamlit application that supports interactive predictions, prediction logging and data drift monitoring.

The project demonstrates the practical implementation of machine learning systems beyond model development, with an emphasis on reproducibility, modularity, experiment management and monitoring.

## Disclaimer

This project was developed for educational and research purposes. It is not intended for real-world customer retention decisions or automated business decisions without additional validation.
