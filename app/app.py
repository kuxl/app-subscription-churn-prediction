import sys
import os
import pandas as pd
import streamlit as st

sys.path.insert(0, ".")

from src.predict import predict
from src.logger import log_prediction
from src.monitoring import detect_drift
from src.monitoring import MIN_PRODUCTION_SAMPLES

st.set_page_config(page_title="RetainIQ | Churn Console", page_icon="🎯", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #1e1b4b, #4f46e5, #0d9488); padding: 28px; border-radius: 16px; color: white; margin-bottom: 16px;}
.risk {padding: 24px; border-radius: 16px; text-align: center; color: white;}
.big {font-size: 42px; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

prediction_count = len(pd.read_csv("logs/predictions.csv")) if os.path.exists("logs/predictions.csv") else 0

with st.sidebar:
    st.title("🎯 RetainIQ")
    st.caption("Subscription Churn Console")
    st.subheader("Active Model")
    st.info("Gradient Boosting")
    col1, col2 = st.columns(2)
    col1.metric("Val Accuracy", "72.64%")
    col2.metric("Val ROC-AUC", "80.41%")
    col1.metric("Val F1-Score", "72.02%")
    col2.metric("Features", "6")
    model_size = os.path.getsize("models/model.pkl") / (1024 ** 2)
    col1.metric("Predictions", prediction_count)
    st.caption(f"Model size: {model_size:.2f} MB")
    with st.expander("Why this model?"):
        st.write("Selected based on cross-validation ROC-AUC score.")
        st.write("Features reduced from 15 to 6.")
        st.write("Hyperparameters tuned using Optuna.")
    st.divider()
    st.caption("Educational Machine Learning Project")

st.markdown("""
<div class="hero"><div class="big">Know who is leaving, before they leave</div><div>Predict churn risk, test retention actions and monitor data drift.</div></div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🎯 Risk Studio", "📊 Model Report", "🛡️ Drift Monitor"])

with tab1:
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form("customer_form"):
            st.subheader("Customer Profile")
            col1, col2 = st.columns(2)
            with col1:
                plan_name = st.selectbox("Plan Name", ["Basic", "Standard", "Premium", "Family", "Student"])
                billing_cycle = st.selectbox("Billing Cycle", ["Monthly", "Quarterly", "Annual"])
                auto_renew = st.selectbox("Auto Renew", ["Yes", "No"])
            with col2:
                add_on_pack = st.selectbox("Add-on Pack", ["No Add-on", "Cloud Storage", "Ad-free", "Premium Support", "Extra Screens"])
                support_contacted = st.selectbox("Support Contacted", ["No", "Yes"])
                usage_hours = st.number_input("Usage Hours Last Month", min_value=0.0, value=6.0, step=0.5)
            tenure_months = st.slider("Tenure (Months)", 1, 60, 24)
            submitted = st.form_submit_button("Analyze Churn Risk", type="primary")

    if submitted:
        customer_data = {"plan_name": plan_name, "billing_cycle": billing_cycle, "auto_renew": auto_renew, "discount_type": "No Discount", "add_on_pack": add_on_pack, "support_contacted": support_contacted, "signup_channel": "Web", "device_os": "Android", "country_code": "IN", "monthly_spend": 12.0, "tenure_months": tenure_months, "usage_hours_last_month": usage_hours}
        input_data = pd.DataFrame([customer_data])
        prediction, probability = predict(input_data)
        log_prediction(input_data, prediction, probability)
        st.session_state["customer"] = customer_data
        st.session_state["prediction"] = int(prediction[0])
        st.session_state["probability"] = float(probability[0])
        st.rerun()

    with right:
        st.subheader("Risk Score")
        if "probability" not in st.session_state:
            st.info("Fill in the customer profile and click Analyze Churn Risk.")
        else:
            probability = st.session_state["probability"]
            level, color = (("High Risk", "#dc2626") if probability >= 0.7 else ("Medium Risk", "#d97706") if probability >= 0.4 else ("Low Risk", "#059669"))
            status = "Will Churn" if st.session_state["prediction"] == 1 else "Will Stay"
            st.markdown(f'<div class="risk" style="background: {color};"><div>{level}</div><div class="big">{probability * 100:.1f}%</div><div>Predicted Status: {status}</div></div>', unsafe_allow_html=True)
            st.progress(probability)

    if "customer" in st.session_state:
        st.divider()
        st.subheader("🧪 Retention Simulator")
        st.write("How would the risk change if we changed one thing for this customer?")
        actions = [("Turn on auto renew", "auto_renew", "Yes"), ("Move to annual billing", "billing_cycle", "Annual"), ("Add Premium Support", "add_on_pack", "Premium Support")]
        for column, (title, feature, new_value) in zip(st.columns(3), actions):
            new_customer = st.session_state["customer"].copy()
            new_customer[feature] = new_value
            _, new_probability = predict(pd.DataFrame([new_customer]))
            change = (new_probability[0] - st.session_state["probability"]) * 100
            with column.container(border=True):
                if st.session_state["customer"][feature] == new_value:
                    st.metric(title, "Already active")
                else:
                    st.metric(title, f"{new_probability[0] * 100:.1f}%", f"{change:+.1f} points", delta_color="inverse")
        st.caption("These are model estimates, not proof that an action will keep the customer.")

with tab2:
    st.header("Model Performance Report")
    reports = {"Baseline Models": "reports/model_comparison.csv", "Optimized Models": "reports/optimization_comparison.csv", "Feature Selection": "reports/feature_selection_comparison.csv", "Final Evaluation": "reports/final_model_evaluation.csv", "Feature Importance": "reports/feature_importance.csv"}
    for title, path in reports.items():
        with st.expander(title, expanded=(title == "Final Evaluation")):
            if os.path.exists(path):
                st.dataframe(pd.read_csv(path).round(4), hide_index=True)
            else:
                st.info("Report unavailable.")

with tab3:
    st.header("Data Drift Monitor")
    st.write("Compares new inputs with the training data using the KS test for numerical features and the Chi-Square test for categorical features.")
    if st.button("Run Drift Check", type="primary"):
        if not os.path.exists("logs/predictions.csv"):
            st.info("No predictions logged yet. Make a prediction first.")
        elif not os.path.exists("data/processed/train.csv"):
            st.warning("Reference training dataset unavailable.")
        elif prediction_count < MIN_PRODUCTION_SAMPLES:
            st.info(
                f"Collect at least {MIN_PRODUCTION_SAMPLES} predictions before running "
                f"drift detection. Current sample: {prediction_count}."
            )
        else:
            try:
                st.session_state["drift_report"] = detect_drift()
            except ValueError as error:
                st.warning(str(error))
    if "drift_report" in st.session_state:
        report = st.session_state["drift_report"]
        drift_count = int(report["drift_detected"].sum())
        col1, col2, col3 = st.columns(3)
        col1.metric("Logged Predictions", prediction_count)
        col2.metric("Monitored Features", len(report))
        col3.metric("Drifted Features", drift_count)
        st.warning("Potential data drift detected.") if drift_count > 0 else st.success("No significant data drift detected.")
        st.dataframe(report.round(4), hide_index=True)
        st.caption("Reliable drift detection needs enough production samples.")
