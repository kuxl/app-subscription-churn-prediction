🚀 App Subscription Churn Prediction | End-to-End ML & MLOps
Python | Scikit-learn | XGBoost | LightGBM | Optuna | MLflow | DVC | Streamlit | Docker | GitHub Actions

An end-to-end Machine Learning and MLOps project that predicts whether an app subscriber is likely to cancel their subscription in the following month.

Built using 284,000 customer records, covering the complete ML lifecycle, from data preprocessing and model optimization to deployment, experiment tracking, and production drift monitoring.
🏛️ System Architecture
Raw Data → Data Validation → Preprocessing → Feature Engineering
    ↓
Model Training → Hyperparameter Optimization → Feature Selection
    ↓
Evaluation → Model Serialization → Streamlit Deployment
    ↓
Prediction Logging → Drift Monitoring → Alerts & Retraining


Infrastructure: MLflow, DVC, Docker, GitHub Actions.
⚡ Key Features
1. Data Engineering & Preprocessing
- Processed 284,000 records and removed 4,000 duplicates.
- Performed EDA, missing-value handling, and categorical standardization.
- Engineered three behavioral features.
- Applied Median/Mode Imputation, One-Hot Encoding, and Robust Scaling.
- Used stratified train-test splitting.
Dataset	Records
Training	224,000
Testing	56,000
Total	280,000

2. Model Development & Optimization
Benchmarked six classification algorithms using stratified 5-fold cross-validation.
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
Used Optuna (30 trials per model) to optimize Gradient Boosting and LightGBM, with ROC-AUC as the objective.

Final Model: Gradient Boosting
Metric	Test Result
Accuracy	72.36%
Precision	73.26%
Recall	70.43%
F1-Score	71.82%
ROC-AUC	80.24%

3. Feature Selection
Reduced input features by 60% using feature importance.
- Original Features: 15
- Selected Features: 6
- Most influential: Auto-renewal, Support Contact, and Plan Name.
4. Streamlit Application
- Interactive customer input and churn predictions.
- Churn probability estimation.
- Prediction history and model information.
- Feature-level drift analysis.
- Monitoring reports.
5. MLOps Integration
Technology	Purpose
MLflow	Experiment tracking
DVC	Pipeline reproducibility
Docker	Application containerization
GitHub Actions	CI/CD automation
Pytest	Automated testing
Joblib	Model serialization

6. Production Monitoring
- Logs predictions and customer inputs.
- Uses Kolmogorov-Smirnov and Chi-Square tests.
- Applies Benjamini-Hochberg correction.
- Monitors six selected features.
- Generates drift reports and optional webhook alerts.
- Supports conditional model retraining.
7. CI/CD & Continuous Training
GitHub Actions automates:
- Pytest execution.
- DVC pipeline validation.
- Model quality checks.
- Docker image building and smoke testing.
- Scheduled drift checks and conditional retraining.
📊 Key Business Insights
- Customers without auto-renewal have a 79.9% churn rate.
- Customers contacting support have a 68.8% churn rate.
- Basic subscribers show the highest churn at 63.6%.
- Monthly subscribers have higher churn than quarterly and annual subscribers.
🛠️ Technology Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Optuna, MLflow, DVC, Streamlit, SciPy, Joblib, Pytest, Docker, GitHub Actions, Git.
🚀 Installation & Execution
git clone https://github.com/kuxl/app-subscription-churn-prediction.git

cd app-subscription-churn-prediction

python -m venv venv

pip install -r requirements-dev.txt

dvc repro

python -m streamlit run app.py


Access: http://localhost:8501
🐳 Docker Deployment
docker build -t app-subscription-churn .
docker run -d -p 8501:8501 app-subscription-churn


🏁 Conclusion
This project demonstrates an end-to-end ML and MLOps workflow, combining predictive modeling, feature optimization, deployment, experiment tracking, data versioning, and production monitoring.

The final Gradient Boosting model achieved 72.36% test accuracy and 80.24% ROC-AUC, with a 60% reduction in input features.
🔗 Project Links
- GitHub: https://github.com/kuxl/app-subscription-churn-prediction
- Live Application: https://app-subscription-churn-prediction-brtctculsowcxp3ynwwixn.streamlit.app/
