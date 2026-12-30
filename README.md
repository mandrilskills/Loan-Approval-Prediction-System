# Loan Approval Prediction & AI Remediation System

An explainable ML + Generative AI loan evaluation app built with **Streamlit**, **Scikit-Learn**, **LangChain**, and **Google Gemini**.

## Architecture
1. **`model.py`**: Trains the Decision Tree classifier (`loan_data.csv`), computes Approved vs. Rejected dataset benchmarks, and extracts the exact decision tree path traversed by each applicant.
2. **`llm_analyzer.py`**: Connects **LangChain** (`ChatPromptTemplate` + `ChatGoogleGenerativeAI`) with **Pydantic structured outputs** (`LoanAnalysisReport`) to generate a grounded explanation of why the loan was approved or rejected, a risk assessment, a prioritized remediation plan, and numeric target milestones.
3. **`app.py`**: Interactive Streamlit dashboard displaying the ML verdict, KPI benchmark deltas, decision tree rules, structured Gemini analysis, and a downloadable Markdown report.

## Setup & Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your Google Gemini API key:**
   Copy `.env.example` to `.env` and add your key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   GOOGLE_API_KEY=your_actual_api_key
   ```
   *(You can also paste the API key directly into the Streamlit sidebar at runtime.)*

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
