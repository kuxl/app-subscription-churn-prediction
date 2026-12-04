# 🚀 App Subscription Churn Prediction | End-to-End ML & MLOps

**Python | Scikit-learn | XGBoost | LightGBM | Optuna | MLflow | DVC | Streamlit | Docker | GitHub Actions**

An end-to-end **Machine Learning and MLOps project** that predicts whether an app subscriber is likely to cancel their subscription in the following month.

Built using **284,000 customer records**, covering the complete ML lifecycle, from data preprocessing and model optimization to deployment, experiment tracking, and production drift monitoring.

---

## 🏛️ System Architecture

```text
Raw Data → Data Validation → Preprocessing → Feature Engineering
    ↓
Model Training → Hyperparameter Optimization → Feature Selection
    ↓
Evaluation → Model Serialization → Streamlit Deployment
    ↓
Prediction Logging → Drift Monitoring → Alerts & Retraining
```

**Infrastructure:** MLflow | DVC | Docker | GitHub Actions

---

## ⚡ Key Features

### **1. Data Engineering & Preprocessing**

- Processed **284,000 records** and removed **4,000 duplicates**.
- Performed Exploratory Data Analysis (EDA), missing-value handling, and categorical standardization.
- Engineered **three behavioral features**.
- Applied Median/Mode Imputation, One-Hot Encoding, and Robust Scaling.
- Used stratified train-test splitting.

**Dataset Distribution**

| Dataset | Records |
|:---|---:|
| Training | 224,000 |
| Testing | 56,000 |
| **Total** | **280,000** |

### **2. Model Development & Optimization**

Benchmarked **six classification algorithms** using stratified 5-fold cross-validation.

**Algorithms Evaluated:**

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

Used **Optuna (30 trials per model)** to optimize Gradient Boosting and LightGBM, with ROC-AUC as the optimization objective.

**Final Selected Model: Gradient Boosting**

| Evaluation Metric | Test Result |
|:---|---:|
| Accuracy | **72.36%** |
| Precision | **73.26%** |
| Recall | **70.43%** |
| F1-Score | **71.82%** |
| ROC-AUC | **80.24%** |

### **3. Feature Selection**

Reduced the input feature space by **60%** using feature importance.

| Feature Selection | Count |
|:---|---:|
| Original Features | 15 |
| Selected Features | 6 |
| **Feature Reduction** | **60%** |

**Most Influential Features:**
- Auto-renewal
- Support Contact
- Plan Name

### **4. Streamlit Application**

- Interactive customer input and churn predictions.
- Churn probability estimation.
- Prediction history and model information.
- Feature-level drift analysis.
- Production monitoring reports.

### **5. MLOps Integration**

| Technology | Purpose |
|:---|:---|
| **MLflow** | Experiment tracking |
| **DVC** | Pipeline reproducibility |
| **Docker** | Application containerization |
| **GitHub Actions** | CI/CD automation |
| **Pytest** | Automated testing |
| **Joblib** | Model serialization |

### **6. Production Monitoring**

- Logs predictions and customer inputs.
- Uses **Kolmogorov-Smirnov (KS)** and **Chi-Square tests**.
- Applies **Benjamini-Hochberg correction** for multiple statistical comparisons.
- Monitors six selected features.
- Generates drift reports and optional webhook alerts.
- Supports conditional model retraining.

### **7. CI/CD & Continuous Training**

GitHub Actions automates the following workflows:

- Pytest execution.
- DVC pipeline validation.
- Model quality checks.
- Docker image building and smoke testing.
- Scheduled drift checks and conditional retraining.

---

## 📊 Key Business Insights

| Customer Segment / Behavior | Churn Rate |
|:---|---:|
| Customers without Auto-renewal | **79.9%** |
| Customers contacting Support | **68.8%** |
| Basic Plan Subscribers | **63.6%** |

**Additional Insight:** Monthly subscribers exhibit higher churn compared to quarterly and annual subscribers.

---

## 🛠️ Technology Stack

**Programming:** Python

**Data Processing:** Pandas, NumPy

**Machine Learning:** Scikit-learn, XGBoost, LightGBM

**Hyperparameter Optimization:** Optuna

**Experiment Tracking:** MLflow

**Data Versioning:** DVC

**Application Development:** Streamlit

**Statistical Analysis:** SciPy

**Model Serialization:** Joblib

**Testing:** Pytest

**Deployment:** Docker

**Automation & Version Control:** GitHub Actions, Git

---

## 🚀 Installation & Execution

**1. Clone the Repository**

```bash
git clone https://github.com/kuxl/app-subscription-churn-prediction.git
```

**2. Navigate to the Project Directory**

```bash
cd app-subscription-churn-prediction
```

**3. Create a Virtual Environment**

```bash
python -m venv venv
```

**4. Install Dependencies**

```bash
pip install -r requirements-dev.txt
```

**5. Reproduce the ML Pipeline**

```bash
dvc repro
```

**6. Launch the Streamlit Application**

```bash
python -m streamlit run app.py
```

**Application URL:** `http://localhost:8501`

---

## 🐳 Docker Deployment

**Build the Docker Image**

```bash
docker build -t app-subscription-churn .
```

**Run the Container**

```bash
docker run -d -p 8501:8501 app-subscription-churn
```

---

## 🏁 Conclusion

This project demonstrates a comprehensive **end-to-end Machine Learning and MLOps workflow**, combining predictive modeling, feature optimization, deployment, experiment tracking, data versioning, automated testing, and production monitoring.

The final **Gradient Boosting model** achieved:

- **72.36% Test Accuracy**
- **80.24% ROC-AUC**
- **60% Reduction in Input Features**

The implementation brings together machine learning development and production-oriented MLOps practices in a single reproducible system.

---

## 🔗 Project Links

- **GitHub Repository:** [App Subscription Churn Prediction](https://github.com/kuxl/app-subscription-churn-prediction)
- **Live Application:** [Launch Streamlit Application](https://app-subscription-churn-prediction-brtctculsowcxp3ynwwixn.streamlit.app/)

---

**Disclaimer:** Developed for educational and research purposes. Real-world deployment requires additional validation.
