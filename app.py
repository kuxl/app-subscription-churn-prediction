
import sys
import os
import pandas as pd
import streamlit as st

sys.path.insert(0, ".")

from src.predict import predict
from src.logger import log_prediction
from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    InsufficientDataError,
    compare_data,
    load_inference_logs,
    REFERENCE_PATH,
    write_report
)


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="App Subscription Churn Prediction",
    page_icon="🎯",
    layout="wide"
)


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.hero {
    background: linear-gradient(120deg, #1e1b4b, #4f46e5, #0d9488);
    padding: 28px;
    border-radius: 16px;
    color: white;
    margin-bottom: 16px;
}

.risk {
    padding: 24px;
    border-radius: 16px;
    text-align: center;
    color: white;
}

.big {
    font-size: 42px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. PREDICTION COUNT
# ==========================================================

prediction_count = (
    len(pd.read_csv(INFERENCE_LOG_PATH))
    if INFERENCE_LOG_PATH.exists()
    else 0
)


# ==========================================================
# 4. SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("🎯 App Subscription Churn Prediction")

    st.caption(
        "Customer Retention & Churn Intelligence Platform"
    )

    st.divider()

    st.subheader("Active Model")

    st.info("Gradient Boosting")

    col1, col2 = st.columns(2)

    col1.metric("Val Accuracy", "72.64%")
    col2.metric("Val ROC-AUC", "80.41%")

    col1.metric("Val F1-Score", "72.02%")
    col2.metric("Features", "6")

    model_size = (
        os.path.getsize("models/model.pkl") / (1024 ** 2)
    )

    col1.metric("Predictions", prediction_count)

    st.caption(f"Model size: {model_size:.2f} MB")

    with st.expander("Why this model?"):

        st.write(
            "Selected based on cross-validation ROC-AUC score."
        )

        st.write(
            "Features reduced from 15 to 6."
        )

        st.write(
            "Hyperparameters tuned using Optuna."
        )

    st.divider()

    st.caption(
        "Machine Learning & Predictive Analytics Project"
    )


# ==========================================================
# 5. HERO SECTION
# ==========================================================

hero_html = """
<div class="hero">
    <div class="big">Know who is leaving, before they leave</div>
    <div>Predict churn risk, test retention actions and monitor data drift.</div>
</div>
"""

st.markdown(
    hero_html,
    unsafe_allow_html=True
)


# ==========================================================
# 6. NAVIGATION TABS
# ==========================================================

tab1, tab2, tab3 = st.tabs([
    "🎯 Risk Studio",
    "📊 Model Report",
    "🛡️ Drift Monitor"
])


# ==========================================================
# TAB 1: RISK STUDIO
# ==========================================================

with tab1:

    left, right = st.columns(
        [3, 2],
        gap="large"
    )

    # ------------------------------------------------------
    # CUSTOMER PROFILE
    # ------------------------------------------------------

    with left:

        with st.form("customer_form"):

            st.subheader("Customer Profile")

            col1, col2 = st.columns(2)

            with col1:

                plan_name = st.selectbox(
                    "Plan Name",
                    [
                        "Basic",
                        "Standard",
                        "Premium",
                        "Family",
                        "Student"
                    ]
                )

                billing_cycle = st.selectbox(
                    "Billing Cycle",
                    [
                        "Monthly",
                        "Quarterly",
                        "Annual"
                    ]
                )

                auto_renew = st.selectbox(
                    "Auto Renew",
                    [
                        "Yes",
                        "No"
                    ]
                )

            with col2:

                add_on_pack = st.selectbox(
                    "Add-on Pack",
                    [
                        "No Add-on",
                        "Cloud Storage",
                        "Ad-free",
                        "Premium Support",
                        "Extra Screens"
                    ]
                )

                support_contacted = st.selectbox(
                    "Support Contacted",
                    [
                        "No",
                        "Yes"
                    ]
                )

                usage_hours = st.number_input(
                    "Usage Hours Last Month",
                    min_value=0.0,
                    value=6.0,
                    step=0.5
                )

            tenure_months = st.slider(
                "Tenure (Months)",
                1,
                60,
                24
            )

            submitted = st.form_submit_button(
                "Analyze Churn Risk",
                type="primary"
            )


    # ------------------------------------------------------
    # CHURN PREDICTION
    # ------------------------------------------------------

    if submitted:

        customer_data = {

            "plan_name": plan_name,

            "billing_cycle": billing_cycle,

            "auto_renew": auto_renew,

            "discount_type": "No Discount",

            "add_on_pack": add_on_pack,

            "support_contacted": support_contacted,

            "signup_channel": "Web",

            "device_os": "Android",

            "country_code": "IN",

            "monthly_spend": 12.0,

            "tenure_months": tenure_months,

            "usage_hours_last_month": usage_hours

        }

        input_data = pd.DataFrame(
            [customer_data]
        )

        prediction, probability = predict(
            input_data
        )

        log_prediction(
            input_data,
            prediction,
            probability
        )

        st.session_state["customer"] = customer_data

        st.session_state["prediction"] = int(
            prediction[0]
        )

        st.session_state["probability"] = float(
            probability[0]
        )

        st.rerun()


    # ------------------------------------------------------
    # RISK SCORE DISPLAY
    # ------------------------------------------------------

    with right:

        st.subheader("Risk Score")

        if "probability" not in st.session_state:

            st.info(
                "Fill in the customer profile and click Analyze Churn Risk."
            )

        else:

            probability = st.session_state["probability"]

            if probability >= 0.7:

                level = "High Risk"
                color = "#dc2626"

            elif probability >= 0.4:

                level = "Medium Risk"
                color = "#d97706"

            else:

                level = "Low Risk"
                color = "#059669"

            status = (
                "Will Churn"
                if st.session_state["prediction"] == 1
                else "Will Stay"
            )

            # Build HTML without Markdown code-block indentation

            risk_html = (
                f'<div class="risk" style="background:{color};">'
                f'<div>{level}</div>'
                f'<div class="big">{probability * 100:.1f}%</div>'
                f'<div>Predicted Status: {status}</div>'
                f'</div>'
            )

            st.markdown(
                risk_html,
                unsafe_allow_html=True
            )

            st.progress(probability)


    # ------------------------------------------------------
    # RETENTION SIMULATOR
    # ------------------------------------------------------

    if "customer" in st.session_state:

        st.divider()

        st.subheader("🧪 Retention Simulator")

        st.write(
            "How would the risk change if we changed one thing for this customer?"
        )

        actions = [

            (
                "Turn on auto renew",
                "auto_renew",
                "Yes"
            ),

            (
                "Move to annual billing",
                "billing_cycle",
                "Annual"
            ),

            (
                "Add Premium Support",
                "add_on_pack",
                "Premium Support"
            )

        ]

        for column, (
            title,
            feature,
            new_value
        ) in zip(
            st.columns(3),
            actions
        ):

            new_customer = (
                st.session_state["customer"].copy()
            )

            new_customer[feature] = new_value

            _, new_probability = predict(
                pd.DataFrame([new_customer])
            )

            change = (
                new_probability[0]
                - st.session_state["probability"]
            ) * 100

            with column.container(border=True):

                if (
                    st.session_state["customer"][feature]
                    == new_value
                ):

                    st.metric(
                        title,
                        "Already active"
                    )

                else:

                    st.metric(
                        title,
                        f"{new_probability[0] * 100:.1f}%",
                        f"{change:+.1f} points",
                        delta_color="inverse"
                    )

        st.caption(
            "These are model estimates, not proof that an action will keep the customer."
        )


# ==========================================================
# TAB 2: MODEL PERFORMANCE REPORT
# ==========================================================

with tab2:

    st.header("Model Performance Report")

    reports = {

        "Baseline Models":
        "reports/model_comparison.csv",

        "Optimized Models":
        "reports/optimization_comparison.csv",

        "Feature Selection":
        "reports/feature_selection_comparison.csv",

        "Final Evaluation":
        "reports/final_model_evaluation.csv",

        "Feature Importance":
        "reports/feature_importance.csv"

    }

    for title, path in reports.items():

        with st.expander(
            title,
            expanded=(title == "Final Evaluation")
        ):

            if os.path.exists(path):

                st.dataframe(
                    pd.read_csv(path).round(4),
                    hide_index=True,
                    use_container_width=True
                )

            else:

                st.info("Report unavailable.")


# ==========================================================
# TAB 3: DATA DRIFT MONITOR
# ==========================================================

with tab3:

    st.header("Input Data Drift Monitoring")

    st.write(
        "Compare a new batch of input records with the model's "
        "training reference data. Numeric features use the "
        "two-sample Kolmogorov-Smirnov test; categorical features "
        "use a chi-square test. Multiple-testing p-values are "
        "adjusted with Benjamini-Hochberg."
    )

    st.subheader("Upload Current / Production Data")

    st.caption(
        "Upload a CSV with the same input columns as the original "
        "dataset. The target column is optional and is ignored "
        "during drift checks."
    )

    uploaded_current = st.file_uploader(
        "Current Dataset (CSV)",
        type=["csv"],
        key="drift_csv"
    )

    reference_path = REFERENCE_PATH


    # ------------------------------------------------------
    # CHECK REFERENCE DATASET
    # ------------------------------------------------------

    uploaded_reference = None

    if not reference_path.exists():
        st.warning(
            "The hosted service does not include the training reference dataset."
        )

        uploaded_reference = st.file_uploader(
            "Training Reference Dataset (CSV)",
            type=["csv"],
            key="drift_reference_csv"
        )

        st.caption(
            "Upload data/processed/train.csv from the project. "
            "The uploaded reference is used only for this browser session."
        )

    reference_available = reference_path.exists() or uploaded_reference is not None


    def load_reference_data():
        if reference_path.exists():
            return pd.read_csv(reference_path)

        if uploaded_reference is None:
            return None

        uploaded_reference.seek(0)
        return pd.read_csv(uploaded_reference)


    # ------------------------------------------------------
    # UPLOAD CURRENT DATASET
    # ------------------------------------------------------

    if uploaded_current is not None and reference_available:

        try:

            current_data = pd.read_csv(
                uploaded_current
            )

            reference_data = load_reference_data()

            st.caption(
                f"Reference: {len(reference_data):,} training rows "
                f"· Current upload: {len(current_data):,} rows"
            )

            with st.expander("Preview Uploaded Data"):

                st.dataframe(
                    current_data.head(10),
                    hide_index=True,
                    use_container_width=True
                )

            if st.button(
                "Run Drift Detection",
                type="primary",
                key="run_uploaded_drift"
            ):

                with st.spinner(
                    "Comparing current data with the training reference..."
                ):

                    summary, report = compare_data(
                        reference_data,
                        current_data
                    )

                    write_report(
                        summary,
                        report
                    )

                    st.session_state["drift_report"] = report

                    st.session_state["drift_summary"] = summary

        except Exception as error:

            st.error(
                f"Unable to read or compare this CSV: {error}"
            )

    elif uploaded_current is not None:
        st.info("Upload the training reference CSV above before running drift detection.")


    # ------------------------------------------------------
    # LOGGED PREDICTION TRAFFIC
    # ------------------------------------------------------

    elif reference_available:

        st.info(
            "Upload a current dataset to run drift detection. "
            "Each prediction made in this app is also recorded "
            "so you can monitor incoming prediction traffic."
        )

        if (
            INFERENCE_LOG_PATH.exists()
            and st.button(
                "Check Logged Prediction Traffic",
                key="run_logged_drift"
            )
        ):

            st.session_state.pop("drift_report", None)
            st.session_state.pop("drift_summary", None)

            try:
                st.session_state["logged_prediction_records"] = (
                    load_inference_logs(INFERENCE_LOG_PATH)
                )

                summary, details = compare_data(
                    load_reference_data(),
                    st.session_state["logged_prediction_records"]
                )
                write_report(summary, details)

                st.session_state["drift_report"] = details

                st.session_state["drift_summary"] = summary

            except InsufficientDataError as error:
                st.warning(
                    "Drift analysis needs at least two non-null observations "
                    f"per shared feature: {error}. Generate more predictions "
                    "or check that the logged feature columns match the training data."
                )

            except Exception as error:

                st.error(
                    f"Unable to check logged prediction traffic: {error}"
                )

        if "logged_prediction_records" in st.session_state:

            logged_records = st.session_state[
                "logged_prediction_records"
            ]

            st.subheader("Logged Prediction Records")
            st.caption(
                f"Showing {len(logged_records):,} logged prediction records."
            )
            st.dataframe(
                logged_records,
                hide_index=True,
                use_container_width=True
            )

    else:
        st.info("Upload the training reference CSV above to enable drift detection.")


    # ======================================================
    # DRIFT REPORT DISPLAY
    # ======================================================

    if "drift_report" in st.session_state:

        report = st.session_state[
            "drift_report"
        ].copy()


        # --------------------------------------------------
        # HIDE UNNECESSARY FEATURES
        # --------------------------------------------------

        hidden_features = {

            "monthly_spend",

            "signup_channel",

            "device_os",

            "country_code",

            "discount_type"

        }

        report = report.loc[
            ~report["feature"].isin(hidden_features)
        ].copy()


        # --------------------------------------------------
        # CURRENT RECORD COUNT
        # --------------------------------------------------

        if (
            "current_count" in report.columns
            and not report.empty
        ):

            current_records = int(
                report["current_count"].max()
            )

        else:

            current_records = 0


        # --------------------------------------------------
        # REMOVE UNNECESSARY TABLE COLUMNS
        # --------------------------------------------------

        hidden_columns = {

            "reference_mean",

            "current_mean",

            "reference_std",

            "current_std",

            "adjusted_p_value",

            "current_rows",

            "current_count"

        }

        report = report.drop(
            columns=list(hidden_columns),
            errors="ignore"
        )


        # --------------------------------------------------
        # CALCULATE METRICS
        # --------------------------------------------------

        drift_count = int(
            report["drift_detected"].sum()
        )

        monitored_features = len(report)


        # ==================================================
        # DRIFT MONITORING OVERVIEW
        # ==================================================

        st.divider()

        st.subheader("Drift Monitoring Overview")

        col1, col2, col3 = st.columns(
            3,
            gap="large"
        )

        with col1:

            st.metric(
                label="Monitored Features",
                value=monitored_features
            )

        with col2:

            st.metric(
                label="Drifted Features",
                value=drift_count
            )

        with col3:

            st.metric(
                label="Current Records",
                value=current_records
            )


        # ==================================================
        # DRIFT STATUS
        # ==================================================

        st.divider()

        if drift_count > 0:

            st.warning(
                f"Potential data drift detected in {drift_count} features."
            )

        else:

            st.success(
                "No significant data drift detected."
            )


        # ==================================================
        # FEATURE-LEVEL DRIFT ANALYSIS
        # ==================================================

        st.subheader("Feature-Level Drift Analysis")

        st.dataframe(
            report.round(4),
            hide_index=True,
            use_container_width=True
        )


        # ==================================================
        # GENERATED MONITORING REPORTS
        # ==================================================

        report_files = [
            "reports/drift_report.json",
            "reports/drift_report.html",
            "reports/drift_alert.md"
        ]

        available_reports = [
            path for path in report_files if os.path.exists(path)
        ]

        if available_reports:

            st.divider()

            st.subheader("Generated Monitoring Reports")

            cols = st.columns(len(available_reports))

            for col, path in zip(cols, available_reports):

                with open(path, "rb") as report_file:
                    file_bytes = report_file.read()

                with col:
                    st.download_button(
                        f"Download {os.path.basename(path)}",
                        file_bytes,
                        file_name=os.path.basename(path),
                        key=f"download_{path}",
                        use_container_width=True
                    )


        # --------------------------------------------------
        # FOOTER
        # --------------------------------------------------

        st.caption(
            "Reliable drift detection needs enough representative production samples."
        )
