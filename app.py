"""
Streamlit Frontend for the Loan Approval Prediction & AI Remediation System.
Combines a Scikit-Learn Decision Tree classifier with LangChain + Google Gemini
for explainable decision analysis and actionable remediation planning.
"""

import os
import streamlit as st
from dotenv import load_dotenv

from model import LoanApprovalModel
from llm_analyzer import analyze_loan_decision, format_report_as_markdown

load_dotenv()

st.set_page_config(
    page_title="Loan Approval & AI Remediation System",
    page_icon="💰",
    layout="wide",
)


@st.cache_resource
def load_ml_model() -> LoanApprovalModel:
    return LoanApprovalModel("loan_data.csv")


ml_model = load_ml_model()

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    env_api_key = os.getenv("GOOGLE_API_KEY", "")
    api_key = st.text_input(
        "Google Gemini API Key",
        value=env_api_key,
        type="password",
        help="Loaded automatically from GOOGLE_API_KEY in .env, or paste your key here.",
    )
    model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        index=0,
        help="Choose the Google Gemini model used by LangChain for analysis.",
    )

    st.divider()
    st.subheader("📊 ML Model Overview")
    st.metric("Decision Tree Test Accuracy", f"{ml_model.accuracy:.1%}")

    with st.expander("Dataset Benchmarks (Approved Avg)"):
        b = ml_model.approved_benchmarks
        st.write(f"- **Income:** ${b['Income']:,.0f}")
        st.write(f"- **Credit Score:** {b['CreditScore']:.0f}")
        st.write(f"- **Debt-to-Income:** {b['DebtToIncome']:.2f}")
        st.write(f"- **Employment Years:** {b['EmploymentYears']:.1f} yrs")

    with st.expander("Feature Importances"):
        for feat, imp in ml_model.get_feature_importances().items():
            st.write(f"- **{feat}:** {imp:.1%}")

# --- Main Header ---
st.title("💰 Loan Approval Prediction & AI Remediation System")
st.caption("Developed by Mandril Sircar | Powered by Scikit-Learn, LangChain & Google Gemini")
st.write(
    "Enter applicant financial details below to get an instant ML loan decision, "
    "followed by an AI-powered explanation and personalized remediation plan."
)

# --- Applicant Input Form ---
with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input(
            "Annual Income ($)",
            min_value=0.0,
            value=45000.0,
            step=1000.0,
            help="Gross annual income in USD.",
        )
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=660,
            step=5,
            help="Standard credit score between 300 and 850.",
        )
    with col2:
        debt_ratio = st.number_input(
            "Debt-to-Income (DTI) Ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.32,
            step=0.01,
            format="%.2f",
            help="Total monthly debt divided by gross monthly income (e.g., 0.30 = 30%).",
        )
        employment_years = st.number_input(
            "Employment Years",
            min_value=0,
            max_value=50,
            value=3,
            step=1,
            help="Total years of continuous employment.",
        )

    submitted = st.form_submit_button("🔍 Predict & Generate AI Analysis", use_container_width=True)

# --- Prediction & AI Analysis Output ---
if submitted:
    result = ml_model.predict(
        income=income,
        credit_score=int(credit_score),
        debt_ratio=debt_ratio,
        employment_years=int(employment_years),
    )

    st.divider()
    st.subheader("1. Machine Learning Decision")

    if result.approved:
        st.success(f"✅ **Loan Approved** — Model Confidence: **{result.confidence:.2%}**")
    else:
        st.error(f"❌ **Loan Not Approved** — Model Confidence: **{result.confidence:.2%}**")

    # Benchmark Comparison KPI Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Annual Income",
        f"${income:,.0f}",
        delta=f"{income - result.approved_benchmarks['Income']:+,.0f} vs Approved Avg",
    )
    kpi2.metric(
        "Credit Score",
        f"{int(credit_score)}",
        delta=f"{credit_score - result.approved_benchmarks['CreditScore']:+.0f} vs Approved Avg",
    )
    kpi3.metric(
        "Debt-to-Income",
        f"{debt_ratio:.2f}",
        delta=f"{debt_ratio - result.approved_benchmarks['DebtToIncome']:+.2f} vs Approved Avg",
        delta_color="inverse",
    )
    kpi4.metric(
        "Employment Years",
        f"{int(employment_years)} yrs",
        delta=f"{employment_years - result.approved_benchmarks['EmploymentYears']:+.1f} vs Approved Avg",
    )

    with st.expander("🌳 View Decision Tree Rules Triggered", expanded=False):
        if result.decision_path:
            for idx, rule in enumerate(result.decision_path, 1):
                st.markdown(f"**Step {idx}:** `{rule}`")
        else:
            st.write("Direct leaf node classification.")

    # --- LangChain + Google Gemini Analysis ---
    st.divider()
    st.subheader("2. AI Decision Analysis & Remediation Plan (Google Gemini)")

    if not api_key.strip():
        st.warning(
            "⚠️ Please enter your **Google Gemini API Key** in the sidebar (or set `GOOGLE_API_KEY` in `.env`) "
            "to generate the AI explanation and remediation plan."
        )
    else:
        with st.spinner(f"Analyzing decision and building remediation plan with {model_name}..."):
            try:
                report = analyze_loan_decision(
                    result=result,
                    api_key=api_key,
                    model_name=model_name,
                )

                # Executive Summary
                st.markdown("### 📋 Executive Summary")
                st.info(report.decision_summary)

                # Factor-by-Factor Breakdown
                st.markdown("### 🔎 Key Factor Breakdown")
                impact_badge = {
                    "Positive": "🟢 Positive",
                    "Negative": "🔴 Negative",
                    "Neutral": "🟡 Neutral",
                }
                for item in report.key_factors:
                    badge = impact_badge.get(item.impact, item.impact)
                    with st.container(border=True):
                        c1, c2 = st.columns([3, 1])
                        c1.markdown(f"**{item.factor}** (`{item.applicant_value}`)")
                        c2.markdown(f"**{badge}**")
                        st.write(item.explanation)

                # Risk Assessment
                st.markdown("### 🛡️ Risk Assessment")
                st.write(report.risk_assessment)

                # Remediation / Optimization Plan
                plan_heading = (
                    "### 🚀 Financial Optimization Plan"
                    if result.approved
                    else "### 🛠️ Personalized Remediation Plan"
                )
                st.markdown(plan_heading)

                priority_icon = {"High": "🔥", "Medium": "⚡", "Low": "📌"}
                for idx, step in enumerate(report.remediation_plan, 1):
                    icon = priority_icon.get(step.priority, "•")
                    with st.container(border=True):
                        st.markdown(
                            f"**{idx}. {icon} [{step.priority} Priority] {step.action_title}**  \n"
                            f"*Estimated Timeline: {step.expected_timeline}*"
                        )
                        st.write(step.details)

                # Target Milestones
                st.markdown("### 🎯 Concrete Target Milestones")
                for milestone in report.target_milestones:
                    st.markdown(f"- {milestone}")

                # Download Report Button
                md_report = format_report_as_markdown(result, report)
                st.download_button(
                    label="📥 Download Full Analysis & Remediation Report (.md)",
                    data=md_report,
                    file_name="loan_analysis_remediation_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            except Exception as exc:
                st.error(f"Failed to generate Gemini analysis: {exc}")
