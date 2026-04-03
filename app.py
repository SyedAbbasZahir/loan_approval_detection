"""
Loan Approval Prediction System
================================
A Streamlit application that predicts loan approval using a trained ML model.

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────────────────────
# Page Config  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS – refined dark-banking aesthetic
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0a0f1e 0%, #111827 60%, #0d1530 100%);
    color: #e2e8f0;
}

/* ── Header ── */
.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #60a5fa, #a78bfa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0;
    line-height: 1.1;
}
.hero-sub {
    color: #94a3b8;
    font-size: 1.05rem;
    font-weight: 300;
    letter-spacing: 0.02em;
    margin-top: 6px;
    margin-bottom: 30px;
}

/* ── Cards ── */
.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 28px;
    backdrop-filter: blur(10px);
    margin-bottom: 20px;
}
.section-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #60a5fa;
    margin-bottom: 14px;
}

/* ── Result banners ── */
.result-approved {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(52,211,153,0.08));
    border: 1px solid rgba(16,185,129,0.4);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.result-rejected {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(248,113,113,0.08));
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.result-title {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    margin: 8px 0;
}
.result-prob {
    font-size: 1rem;
    color: #94a3b8;
    margin-top: 4px;
}

/* ── Metric chips ── */
.metric-row { display:flex; gap:12px; flex-wrap:wrap; margin-bottom:16px; }
.chip {
    background: rgba(96,165,250,0.1);
    border: 1px solid rgba(96,165,250,0.25);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.82rem;
    color: #93c5fd;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10,15,30,0.95) !important;
    border-right: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stSidebar"] label { color: #94a3b8 !important; font-size: 0.85rem; }

/* ── Inputs ── */
.stSelectbox > div > div, .stNumberInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border-color: rgba(255,255,255,0.12) !important;
    color: #e2e8f0 !important;
}

/* ── Predict button ── */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 36px !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.04em !important;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.08) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH   = "model.pkl"
SCALER_PATH  = "scaler.pkl"
RESULTS_PATH = "model_results.pkl"

GENDER_MAP     = {'Male': 0, 'Female': 1}
EMP_MAP        = {'Employed': 0, 'Self-Employed': 2, 'Unemployed': 1}
MARITAL_MAP    = {'Divorced': 0, 'Married': 1, 'Single': 2}
FEATURE_COLS   = ['Age', 'Gender', 'Income', 'Loan_Amount',
                  'Credit_Score', 'Employment_Status', 'Marital_Status']


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load model and scaler from disk; raise clear error if missing."""
    for path in [MODEL_PATH, SCALER_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"'{path}' not found. Run `python train_model.py` first."
            )
    model   = joblib.load(MODEL_PATH)
    scaler  = joblib.load(SCALER_PATH)
    results = joblib.load(RESULTS_PATH) if os.path.exists(RESULTS_PATH) else {}
    return model, scaler, results


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_input(age, gender, income, loan_amount,
                     credit_score, employment_status, marital_status):
    """Convert raw form values into a scaled numpy array for the model."""
    row = pd.DataFrame([{
        'Age':               age,
        'Gender':            GENDER_MAP[gender],
        'Income':            income,
        'Loan_Amount':       loan_amount,
        'Credit_Score':      credit_score,
        'Employment_Status': EMP_MAP[employment_status],
        'Marital_Status':    MARITAL_MAP[marital_status],
    }])
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────
def predict_loan(model, scaler, input_df):
    """Return (label, approval_probability)."""
    scaled   = scaler.transform(input_df)
    label    = model.predict(scaled)[0]
    proba    = model.predict_proba(scaled)[0]   # [P(reject), P(approve)]
    return int(label), float(proba[1])


# ─────────────────────────────────────────────────────────────────────────────
# Gauge Chart
# ─────────────────────────────────────────────────────────────────────────────
def draw_gauge(prob: float):
    """Draw a half-donut probability gauge using matplotlib."""
    fig, ax = plt.subplots(figsize=(4, 2.2), subplot_kw={'aspect': 'equal'})
    fig.patch.set_alpha(0)
    ax.set_facecolor('none')

    angle = prob * 180          # 0° = full reject, 180° = full approve
    theta_reject  = np.linspace(0, np.radians(180 - angle), 100)
    theta_approve = np.linspace(np.radians(180 - angle), np.radians(180), 100)

    r_outer, r_inner = 1.0, 0.65
    def arc_patch(theta, color):
        x_outer = r_outer * np.cos(theta)
        y_outer = r_outer * np.sin(theta)
        x_inner = r_inner * np.cos(theta[::-1])
        y_inner = r_inner * np.sin(theta[::-1])
        xs = np.concatenate([x_outer, x_inner])
        ys = np.concatenate([y_outer, y_inner])
        ax.fill(xs, ys, color=color, alpha=0.88)

    arc_patch(theta_reject,  '#ef4444')
    arc_patch(theta_approve, '#10b981')

    # Needle
    needle_angle = np.radians(180 - angle)
    ax.plot([0, 0.75 * np.cos(needle_angle)],
            [0, 0.75 * np.sin(needle_angle)],
            color='white', lw=2.5, zorder=5)
    ax.scatter([0], [0], color='white', s=40, zorder=6)

    ax.text(0, -0.12, f"{prob*100:.1f}%", ha='center', va='center',
            fontsize=14, fontweight='bold', color='white',
            fontfamily='DM Sans')

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.3, 1.1)
    ax.axis('off')
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Model Accuracy Bar Chart
# ─────────────────────────────────────────────────────────────────────────────
def draw_accuracy_bars(results: dict):
    fig, ax = plt.subplots(figsize=(5, 2.4))
    fig.patch.set_alpha(0)
    ax.set_facecolor('none')

    names  = list(results.keys())
    values = list(results.values())
    colors = ['#3b82f6', '#6366f1', '#10b981']

    bars = ax.barh(names, values, color=colors[:len(names)],
                   height=0.5, edgecolor='none')
    for bar, val in zip(bars, values):
        ax.text(val - 1, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='right',
                color='white', fontsize=9, fontweight='500')

    ax.set_xlim(0, 105)
    ax.set_xlabel('Accuracy (%)', color='#94a3b8', fontsize=8)
    ax.tick_params(colors='#94a3b8', labelsize=8)
    ax.spines[:].set_color('none')
    ax.tick_params(axis='x', colors='#475569')
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar – Input Form
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 📋 Applicant Details")
        st.markdown("---")

        st.markdown('<p class="section-label">Personal Info</p>',
                    unsafe_allow_html=True)
        age    = st.number_input("Age", min_value=18, max_value=80,
                                 value=30, step=1)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status",
                                      ["Single", "Married", "Divorced"])

        st.markdown("---")
        st.markdown('<p class="section-label">Financial Info</p>',
                    unsafe_allow_html=True)
        income = st.number_input("Annual Income ($)", min_value=0,
                                 max_value=1_000_000, value=55_000,
                                 step=1_000)
        loan_amount = st.number_input("Loan Amount ($)", min_value=1_000,
                                      max_value=1_000_000, value=150_000,
                                      step=1_000)
        credit_score = st.number_input("Credit Score", min_value=300,
                                       max_value=850, value=680, step=1)

        st.markdown("---")
        st.markdown('<p class="section-label">Employment</p>',
                    unsafe_allow_html=True)
        emp_status = st.selectbox("Employment Status",
                                  ["Employed", "Self-Employed", "Unemployed"])

        st.markdown("---")
        predict_clicked = st.button("🔍 Predict Loan Approval")

    return (age, gender, income, loan_amount, credit_score,
            emp_status, marital_status, predict_clicked)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── Load artifacts ────────────────────────────────────────────────────────
    try:
        model, scaler, results = load_artifacts()
    except FileNotFoundError as e:
        st.error(f"⚠️ {e}")
        st.stop()

    # ── Hero Header ───────────────────────────────────────────────────────────
    col_hdr, col_badge = st.columns([3, 1])
    with col_hdr:
        st.markdown('<h1 class="hero-title">Loan Approval<br>Prediction System</h1>',
                    unsafe_allow_html=True)
        st.markdown('<p class="hero-sub">ML-powered decisioning · Instant results · 96% model accuracy</p>',
                    unsafe_allow_html=True)
    with col_badge:
        best_name = max(results, key=results.get) if results else "ML Model"
        st.metric("Best Model", best_name.replace(" ", "\u00a0"), f"{max(results.values()):.1f}%" if results else "")

    st.markdown("---")

    # ── Sidebar form ─────────────────────────────────────────────────────────
    (age, gender, income, loan_amount, credit_score,
     emp_status, marital_status, predict_clicked) = render_sidebar()

    # ── Layout: Result | Model Info ───────────────────────────────────────────
    col_result, col_info = st.columns([3, 2], gap="large")

    with col_result:
        st.markdown('<p class="section-label">Prediction Result</p>',
                    unsafe_allow_html=True)

        if not predict_clicked:
            st.markdown("""
            <div class="card" style="text-align:center; padding:60px 28px;">
                <div style="font-size:3rem; margin-bottom:12px;">🏦</div>
                <div style="color:#94a3b8; font-size:1rem;">
                    Fill in the applicant details in the sidebar<br>
                    and press <strong style="color:#60a5fa;">Predict</strong> to get an instant decision.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # ── Validate ──────────────────────────────────────────────────
            errors = []
            if income <= 0:
                errors.append("Income must be greater than 0.")
            if loan_amount <= 0:
                errors.append("Loan amount must be greater than 0.")
            if not (300 <= credit_score <= 850):
                errors.append("Credit score must be between 300 and 850.")
            if age < 18:
                errors.append("Applicant must be at least 18 years old.")

            if errors:
                for err in errors:
                    st.error(f"❌ {err}")
            else:
                # ── Predict ───────────────────────────────────────────────
                with st.spinner("Analysing application…"):
                    input_df = preprocess_input(
                        age, gender, income, loan_amount,
                        credit_score, emp_status, marital_status
                    )
                    label, prob = predict_loan(model, scaler, input_df)

                # ── Result Banner ─────────────────────────────────────────
                if label == 1:
                    st.markdown(f"""
                    <div class="result-approved">
                        <div style="font-size:3.5rem;">✅</div>
                        <div class="result-title" style="color:#34d399;">Loan Approved</div>
                        <div class="result-prob">Approval probability: <strong>{prob*100:.1f}%</strong></div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-rejected">
                        <div style="font-size:3.5rem;">❌</div>
                        <div class="result-title" style="color:#f87171;">Loan Rejected</div>
                        <div class="result-prob">Approval probability: <strong>{prob*100:.1f}%</strong></div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("")

                # ── Gauge ─────────────────────────────────────────────────
                st.markdown('<p class="section-label">Approval Probability Gauge</p>',
                            unsafe_allow_html=True)
                gauge_fig = draw_gauge(prob)
                st.pyplot(gauge_fig, use_container_width=False)

                # ── Key Factors ───────────────────────────────────────────
                st.markdown('<p class="section-label" style="margin-top:16px;">Application Summary</p>',
                            unsafe_allow_html=True)
                dti = loan_amount / income if income > 0 else 0
                c1, c2, c3 = st.columns(3)
                c1.metric("Debt-to-Income", f"{dti:.2f}x",
                           "✅ Good" if dti < 4 else "⚠️ High")
                c2.metric("Credit Score", credit_score,
                           "✅ Good" if credit_score >= 650 else "⚠️ Low")
                c3.metric("Employment", emp_status,
                           "✅" if emp_status == "Employed" else "⚠️")

    with col_info:
        # ── Model Performance ─────────────────────────────────────────────
        st.markdown('<p class="section-label">Model Comparison</p>',
                    unsafe_allow_html=True)
        if results:
            acc_fig = draw_accuracy_bars(results)
            st.pyplot(acc_fig, use_container_width=True)

        st.markdown("")

        # ── What We Analyse ───────────────────────────────────────────────
        st.markdown("""
        <div class="card">
            <p class="section-label">What We Analyse</p>
            <ul style="color:#94a3b8; font-size:0.87rem; line-height:1.9; padding-left:18px; margin:0;">
                <li><strong style="color:#e2e8f0;">Credit Score</strong> — repayment history & risk</li>
                <li><strong style="color:#e2e8f0;">Debt-to-Income</strong> — affordability ratio</li>
                <li><strong style="color:#e2e8f0;">Employment</strong> — income stability</li>
                <li><strong style="color:#e2e8f0;">Age</strong> — loan tenure eligibility</li>
                <li><strong style="color:#e2e8f0;">Marital Status</strong> — household context</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # ── Credit Score Legend ───────────────────────────────────────────
        st.markdown("""
        <div class="card">
            <p class="section-label">Credit Score Guide</p>
            <div style="font-size:0.82rem; color:#94a3b8; line-height:2;">
                <span style="color:#ef4444;">■</span> 300–579 &nbsp; Poor<br>
                <span style="color:#f97316;">■</span> 580–669 &nbsp; Fair<br>
                <span style="color:#eab308;">■</span> 670–739 &nbsp; Good<br>
                <span style="color:#22c55e;">■</span> 740–799 &nbsp; Very Good<br>
                <span style="color:#10b981;">■</span> 800–850 &nbsp; Exceptional
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        '<p style="text-align:center; color:#475569; font-size:0.78rem;">'
        'Loan Approval Prediction System · Built with Python & Streamlit · '
        'For educational purposes only</p>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
