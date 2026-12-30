"""
LangChain + Google Gemini integration for explainable loan decision analysis
and personalized remediation planning.
"""

import os
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from model import PredictionResult


class FactorAnalysis(BaseModel):
    """Breakdown of how an individual financial metric affected the decision."""

    factor: str = Field(
        description="Name of the financial metric (e.g., Credit Score, Debt-to-Income Ratio)."
    )
    applicant_value: str = Field(
        description="The applicant's formatted value for this metric."
    )
    impact: Literal["Positive", "Negative", "Neutral"] = Field(
        description="Whether this metric helped, hurt, or had neutral effect on approval."
    )
    explanation: str = Field(
        description="Concise explanation referencing the model's decision rules and dataset benchmarks."
    )


class RemediationStep(BaseModel):
    """A single actionable remediation or financial optimization step."""

    priority: Literal["High", "Medium", "Low"] = Field(
        description="Priority level of this action."
    )
    action_title: str = Field(
        description="Short, clear title of the recommended action."
    )
    details: str = Field(
        description="Specific, practical steps the applicant should take."
    )
    expected_timeline: str = Field(
        description="Realistic timeframe to see results (e.g., '3–6 months')."
    )


class LoanAnalysisReport(BaseModel):
    """Structured loan decision analysis and remediation plan returned by Gemini."""

    decision_summary: str = Field(
        description="A clear 2–3 sentence executive summary explaining why the loan was approved or rejected."
    )
    key_factors: List[FactorAnalysis] = Field(
        description="Factor-by-factor analysis covering Income, Credit Score, Debt-to-Income Ratio, and Employment Years."
    )
    risk_assessment: str = Field(
        description="Concise assessment of the applicant's overall lending risk profile."
    )
    remediation_plan: List[RemediationStep] = Field(
        description=(
            "If rejected: prioritized remediation steps to qualify for approval. "
            "If approved: optimization steps to secure lower interest rates and maintain strong credit health."
        )
    )
    target_milestones: List[str] = Field(
        description="3–4 concrete, measurable numeric milestones tailored to the applicant's current metrics."
    )


SYSTEM_PROMPT = """You are a senior credit risk analyst and financial advisor.
Your job is to explain a machine learning loan approval prediction clearly, empathetically, and accurately,
and provide a concrete, actionable remediation (or optimization) plan.

Rules:
1. Ground your explanation directly in the Decision Tree's triggered rules, feature importances,
   and the dataset's Approved vs. Rejected benchmarks provided in the prompt.
2. Never fabricate applicant numbers—use the exact values supplied.
3. If the loan is NOT APPROVED, focus the remediation plan on closing the exact gaps that caused rejection
   (especially the metrics appearing in the Decision Tree rules).
4. If the loan is APPROVED, explain what strengths drove approval and provide a proactive optimization plan
   (e.g., improving DTI or Credit Score further for better APR terms, maintaining employment stability).
5. Keep language clear, structured, and accessible to a non-technical loan applicant."""

HUMAN_PROMPT = """Analyze the following loan application and machine learning model output:

=== ML MODEL DECISION ===
Decision: {decision}
Model Confidence: {confidence}
Decision Tree Rules Triggered:
{decision_path}

=== APPLICANT PROFILE ===
- Annual Income: ${income:,.2f}
- Credit Score: {credit_score}
- Debt-to-Income (DTI) Ratio: {dti:.2f} ({dti_pct:.1f}%)
- Employment Tenure: {employment_years} years

=== DATASET BENCHMARKS (Approved vs. Rejected Averages) ===
- Income: Approved Avg = ${app_income:,.2f} | Rejected Avg = ${rej_income:,.2f} | Gap: {gap_income}
- Credit Score: Approved Avg = {app_cs:.0f} | Rejected Avg = {rej_cs:.0f} | Gap: {gap_cs}
- Debt-to-Income: Approved Avg = {app_dti:.2f} | Rejected Avg = {rej_dti:.2f} | Gap: {gap_dti}
- Employment Years: Approved Avg = {app_emp:.1f} | Rejected Avg = {rej_emp:.1f} | Gap: {gap_emp}

=== MODEL FEATURE IMPORTANCES ===
{feature_importances}

Generate a comprehensive, structured analysis and remediation plan."""


def analyze_loan_decision(
    result: PredictionResult,
    api_key: Optional[str] = None,
    model_name: str = "gemini-3.5-flash-lite",
) -> LoanAnalysisReport:
    """
    Invoke Google Gemini via LangChain to generate a structured explanation
    and remediation plan for the given PredictionResult.
    """
    resolved_key = (api_key or os.getenv("GOOGLE_API_KEY", "")).strip()
    if not resolved_key:
        raise ValueError(
            "Google Gemini API key not found. Please set GOOGLE_API_KEY in your .env file "
            "or enter it on the page."
        )

    # Note: gemini-3.5-flash-lite does not support custom temperature/top_p/top_k parameters.
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=resolved_key,
    )

    structured_llm = llm.with_structured_output(LoanAnalysisReport)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )

    chain = prompt | structured_llm

    decision_path_str = (
        "\n".join(f"  {i + 1}. {rule}" for i, rule in enumerate(result.decision_path))
        if result.decision_path
        else "  (Direct leaf node)"
    )
    importances_str = "\n".join(
        f"  - {feat}: {imp:.2%}" for feat, imp in result.feature_importances.items()
    )

    payload = {
        "decision": result.label,
        "confidence": f"{result.confidence:.2%}",
        "decision_path": decision_path_str,
        "income": result.applicant_data["Income"],
        "credit_score": result.applicant_data["CreditScore"],
        "dti": result.applicant_data["DebtToIncome"],
        "dti_pct": result.applicant_data["DebtToIncome"] * 100,
        "employment_years": result.applicant_data["EmploymentYears"],
        "app_income": result.approved_benchmarks["Income"],
        "rej_income": result.rejected_benchmarks["Income"],
        "gap_income": result.benchmark_gaps["Income"],
        "app_cs": result.approved_benchmarks["CreditScore"],
        "rej_cs": result.rejected_benchmarks["CreditScore"],
        "gap_cs": result.benchmark_gaps["CreditScore"],
        "app_dti": result.approved_benchmarks["DebtToIncome"],
        "rej_dti": result.rejected_benchmarks["DebtToIncome"],
        "gap_dti": result.benchmark_gaps["DebtToIncome"],
        "app_emp": result.approved_benchmarks["EmploymentYears"],
        "rej_emp": result.rejected_benchmarks["EmploymentYears"],
        "gap_emp": result.benchmark_gaps["EmploymentYears"],
        "feature_importances": importances_str,
    }

    return chain.invoke(payload)


def format_report_as_markdown(
    result: PredictionResult, report: LoanAnalysisReport
) -> str:
    """Convert the ML result and Gemini analysis into a downloadable Markdown report."""
    lines = [
        "# Loan Approval Analysis & Remediation Report",
        "",
        f"**Decision:** {result.label} (Confidence: {result.confidence:.2%})",
        "",
        "## Applicant Profile",
        f"- **Annual Income:** ${result.applicant_data['Income']:,.2f}",
        f"- **Credit Score:** {result.applicant_data['CreditScore']}",
        f"- **Debt-to-Income Ratio:** {result.applicant_data['DebtToIncome']:.2f}",
        f"- **Employment Years:** {result.applicant_data['EmploymentYears']}",
        "",
        "## Executive Summary",
        report.decision_summary,
        "",
        "## Key Factor Breakdown",
    ]
    for f in report.key_factors:
        lines.append(
            f"- **{f.factor}** ({f.applicant_value}) — *{f.impact}*: {f.explanation}"
        )

    lines.extend(
        [
            "",
            "## Risk Assessment",
            report.risk_assessment,
            "",
            "## Remediation / Optimization Plan",
        ]
    )
    for idx, step in enumerate(report.remediation_plan, 1):
        lines.append(
            f"{idx}. **[{step.priority} Priority] {step.action_title}** *(Timeline: {step.expected_timeline})*\n"
            f"   - {step.details}"
        )

    lines.extend(["", "## Target Milestones"])
    for milestone in report.target_milestones:
        lines.append(f"- {milestone}")

    return "\n".join(lines)
