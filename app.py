"""
DiabetesCare AI - Streamlit Application
========================================
Portfolio-grade diabetes risk prediction app with:
- Patient Input Form with sliders
- BMI Calculator
- Risk Score with Plotly gauge
- SHAP Explanation Panel
- What-If Analysis
- Dark / Light Theme Toggle
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import shap
import joblib
import warnings

warnings.filterwarnings('ignore')

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="DiabetesCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------
# PATHS & LOAD MODELS
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'model')

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    explainer = joblib.load(os.path.join(MODEL_DIR, 'shap_explainer.pkl'))
    feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
    metadata = joblib.load(os.path.join(MODEL_DIR, 'metadata.pkl'))
    return model, scaler, explainer, feature_names, metadata

model, scaler, explainer, feature_names, metadata = load_artifacts()

# -------------------------------------------------
# THEME TOGGLE (Sidebar)
# -------------------------------------------------
with st.sidebar:
    theme_choice = st.radio("🎨 App Theme", ["Dark", "Light"], horizontal=True)
    st.markdown("---")

# Theme color dictionaries
if theme_choice == "Dark":
    t_bg = "#0f0c29"
    t_text = "#ffffff"
    t_card_bg = "linear-gradient(135deg, #1e1b4b, #312e81)"
    t_hero_bg = "linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%)"
    t_hero_text = "white"
    t_info_bg = "linear-gradient(135deg, #1e293b, #334155)"
    t_info_text = "#e2e8f0"
    t_sidebar = "linear-gradient(180deg, #0f0c29 0%, #1a1744 100%)"
    t_grid = "#374151"
    t_gauge_bg = "#1e1b4b"
else:
    t_bg = "#f3f4f6"
    t_text = "#1f2937"
    t_card_bg = "#ffffff"
    t_hero_bg = "linear-gradient(135deg, #4f46e5 0%, #3b82f6 50%, #0ea5e9 100%)"
    t_hero_text = "white"
    t_info_bg = "#ffffff"
    t_info_text = "#1f2937"
    t_sidebar = "linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%)"
    t_grid = "#d1d5db"
    t_gauge_bg = "#f9fafb"

# -------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {{ font-family: 'Inter', sans-serif; }}
    
    div[data-testid="stAppViewContainer"] {{ background: {t_bg} !important; }}
    .stMarkdown, .stText, p, span, label, div[data-testid="stMetricValue"] {{ color: {t_text} !important; }}

    /* Hero Header */
    .hero-header {{
        background: {t_hero_bg};
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        color: {t_hero_text};
        text-align: center;
        box-shadow: 0 10px 40px rgba(0,0,0,0.15);
    }}
    .hero-header h1 {{ font-size: 2.5rem; font-weight: 800; margin: 0; color: white !important; }}
    .hero-header p {{ font-size: 1.1rem; opacity: 0.9; margin: 0.5rem 0 0; color: white !important; }}

    /* Risk Cards */
    .risk-card {{
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        color: white !important;
        box-shadow: 0 4px 24px rgba(0,0,0,0.15);
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .risk-low {{ background: linear-gradient(135deg, #059669, #10b981); }}
    .risk-medium {{ background: linear-gradient(135deg, #d97706, #f59e0b); }}
    .risk-high {{ background: linear-gradient(135deg, #dc2626, #ef4444); }}
    .risk-card h2 {{ font-size: 2.5rem; margin: 0.5rem 0; font-weight: 800; color: white !important; }}

    /* Metric Cards */
    .metric-card {{
        background: {t_card_bg};
        padding: 1.2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.08);
        border: 1px solid {t_grid};
        transition: transform 0.2s ease;
    }}
    .metric-card:hover {{ transform: translateY(-3px); }}
    .metric-card h3 {{ font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; color: {t_text} !important; opacity: 0.7; margin: 0 0 0.5rem; }}
    .metric-card .value {{ font-size: 1.8rem; font-weight: 700; color: {t_text} !important; }}

    /* Info box */
    .info-box {{
        background: {t_info_bg};
        border-left: 4px solid #6366f1;
        padding: 1.2rem;
        border-radius: 0 12px 12px 0;
        color: {t_info_text} !important;
        font-size: 0.95rem;
        margin: 1.5rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{ background: {t_sidebar} !important; }}
    section[data-testid="stSidebar"] .stMarkdown h1, section[data-testid="stSidebar"] .stMarkdown h2, section[data-testid="stSidebar"] .stMarkdown h3 {{ color: { '#a5b4fc' if theme_choice == 'Dark' else '#312e81' } !important; }}

    /* Section headers */
    .section-header {{
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 800;
        font-size: 1.6rem;
        margin: 2rem 0 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid {t_grid};
    }}

    header[data-testid="stHeader"] {{ display: none; }}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------
def get_risk_level(probability):
    if probability < 0.30: return "Low Risk", "risk-low", "#10b981"
    elif probability < 0.60: return "Medium Risk", "risk-medium", "#f59e0b"
    else: return "High Risk", "risk-high", "#ef4444"

def create_gauge(probability):
    risk_label, _, color = get_risk_level(probability)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        number={'suffix': '%', 'font': {'size': 50, 'color': t_text}},
        title={'text': f"Risk Score", 'font': {'size': 20, 'color': t_text}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 2, 'tickcolor': t_grid, 'tickfont': {'color': t_text}},
            'bar': {'color': color, 'thickness': 0.35},
            'bgcolor': t_gauge_bg,
            'borderwidth': 2,
            'bordercolor': t_grid,
            'steps': [
                {'range': [0, 30], 'color': 'rgba(16,185,129,0.1)'},
                {'range': [30, 60], 'color': 'rgba(245,158,11,0.1)'},
                {'range': [60, 100], 'color': 'rgba(239,68,68,0.1)'}
            ],
            'threshold': {'line': {'color': t_text, 'width': 3}, 'thickness': 0.8, 'value': probability * 100}
        }
    ))
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=320, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def create_shap_waterfall(input_values):
    input_scaled = scaler.transform([input_values])
    shap_vals = explainer.shap_values(input_scaled)
    if isinstance(shap_vals, list): shap_vals = shap_vals[1]
    shap_vals = shap_vals.flatten()

    sorted_idx = np.argsort(np.abs(shap_vals))
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_values = shap_vals[sorted_idx]
    colors = ['#ef4444' if v > 0 else '#10b981' for v in sorted_values]

    fig = go.Figure(go.Bar(
        x=sorted_values, y=sorted_features, orientation='h', marker_color=colors,
        text=[f"{v:+.3f}" for v in sorted_values], textposition='auto', textfont={'color': 'white', 'size': 13}
    ))
    fig.update_layout(
        title={'text': 'Feature Contributions', 'font': {'size': 18, 'color': t_text}, 'x': 0.5},
        xaxis_title='SHAP Value (impact on prediction)',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': t_text},
        xaxis={'gridcolor': t_grid, 'zerolinecolor': t_grid}, yaxis={'gridcolor': t_grid},
        height=450, margin=dict(l=10, r=10, t=50, b=30)
    )
    return fig, shap_vals

def predict_risk(input_values):
    input_scaled = scaler.transform([input_values])
    probability = model.predict_proba(input_scaled)[0][1]
    prediction = model.predict(input_scaled)[0]
    return probability, prediction

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
with st.sidebar:
    st.markdown("### 🩺 Patient Information")
    
    with st.expander("📐 BMI Calculator", expanded=False):
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
        height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0, step=0.5)
        calc_bmi = weight / ((height / 100) ** 2)
        st.markdown(f"<div style='background: linear-gradient(135deg, #312e81, #4338ca); padding: 0.8rem; border-radius: 10px; text-align: center; color: white;'><div style='font-size: 0.75rem; opacity: 0.7;'>Calculated BMI</div><div style='font-size: 1.5rem; font-weight: 700;'>{calc_bmi:.1f}</div></div>", unsafe_allow_html=True)
        use_calc_bmi = st.checkbox("Use calculated BMI", value=False)

    st.markdown("#### Clinical Parameters")
    age = st.slider("Age (years)", 21, 81, 33, help="Patient age")
    glucose = st.slider("Glucose (mg/dL)", 0, 200, 120, help="Plasma glucose concentration")
    blood_pressure = st.slider("Blood Pressure (mmHg)", 0, 130, 72, help="Diastolic blood pressure")
    bmi = calc_bmi if use_calc_bmi else st.slider("BMI (kg/m²)", 0.0, 70.0, 32.0, 0.1, help="Body mass index")
    
    pregnancies = st.slider("Pregnancies", 0, 17, 1, help="Number of times pregnant")
    skin_thickness = st.slider("Skin Thickness (mm)", 0, 99, 29, help="Triceps skin fold thickness")
    insulin = st.slider("Insulin (µU/ml)", 0, 846, 125, help="2-Hour serum insulin")
    dpf = st.slider("Diabetes Pedigree Function", 0.08, 2.50, 0.47, 0.01, help="Diabetes pedigree function (genetic influence)")

input_values = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]
probability, prediction = predict_risk(input_values)
risk_label, risk_class, risk_color = get_risk_level(probability)

# -------------------------------------------------
# MAIN DASHBOARD
# -------------------------------------------------

st.markdown("""
<div class="hero-header">
    <h1>🩺 DiabetesCare AI</h1>
    <p>Advanced Diabetes Risk Prediction Dashboard powered by Explainable Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# 1. KEY METRICS ROW
st.markdown('<h2 class="section-header">📋 Patient Overview</h2>', unsafe_allow_html=True)
m1, m2, m3, m4 = st.columns(4)
with m1: st.markdown(f'<div class="metric-card"><h3>Age</h3><div class="value">{age}</div></div>', unsafe_allow_html=True)
with m2: st.markdown(f'<div class="metric-card"><h3>Glucose</h3><div class="value">{glucose}</div></div>', unsafe_allow_html=True)
with m3: st.markdown(f'<div class="metric-card"><h3>BMI</h3><div class="value">{bmi:.1f}</div></div>', unsafe_allow_html=True)
with m4: st.markdown(f'<div class="metric-card"><h3>Blood Pressure</h3><div class="value">{blood_pressure}</div></div>', unsafe_allow_html=True)

# 2. RISK ASSESSMENT ROW
st.markdown('<h2 class="section-header">🎯 Risk Assessment</h2>', unsafe_allow_html=True)
c1, c2 = st.columns([1, 1.2])
with c1:
    st.markdown(f"""
    <div class="risk-card {risk_class}">
        <p style="font-size: 1rem; text-transform: uppercase; letter-spacing: 2px; margin:0;">Diagnostic Model Output</p>
        <h2>{risk_label}</h2>
        <p style="font-size: 1.1rem; margin:0; opacity: 0.9;">Confidence: {probability*100:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.plotly_chart(create_gauge(probability), use_container_width=True)

# 3. EXPLAINABILITY & WHAT-IF (Side-by-Side)
st.markdown('<h2 class="section-header">🧠 Explainability & Simulation</h2>', unsafe_allow_html=True)

exp_col, sim_col = st.columns([1.5, 1])

with exp_col:
    st.markdown("**Feature Contributions (SHAP)**")
    shap_fig, shap_vals = create_shap_waterfall(input_values)
    st.plotly_chart(shap_fig, use_container_width=True)
    st.markdown(f"""
    <div class="info-box" style="margin-top:0;">
        <span style="color:#ef4444;">■ Red</span> pushes toward Diabetic | <span style="color:#10b981;">■ Green</span> pushes toward Non-Diabetic.
    </div>
    """, unsafe_allow_html=True)

with sim_col:
    st.markdown("**What-If Analysis**")
    st.markdown("Modify a feature to simulate risk change.")
    
    wif_feature = st.selectbox("Feature to modify:", feature_names)
    feat_idx = feature_names.index(wif_feature)
    current_val = input_values[feat_idx]

    ranges = {
        'Pregnancies': (0, 17, 1), 'Glucose': (0, 200, 1), 'BloodPressure': (0, 130, 1),
        'SkinThickness': (0, 99, 1), 'Insulin': (0, 846, 1), 'BMI': (0.0, 70.0, 0.1),
        'DiabetesPedigreeFunction': (0.08, 2.50, 0.01), 'Age': (21, 81, 1)
    }
    
    new_val = st.slider(f"New {wif_feature}:", ranges[wif_feature][0], ranges[wif_feature][1], current_val, ranges[wif_feature][2])
    
    # Calculate difference
    whatif_values = input_values.copy()
    whatif_values[feat_idx] = new_val
    wif_prob, _ = predict_risk(whatif_values)
    delta = (wif_prob - probability) * 100
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.metric("Simulated Risk", f"{wif_prob*100:.1f}%", f"{delta:+.1f}%", delta_color="inverse")
    
    st.markdown(f"""
    <div style="margin-top: 1rem; padding: 1rem; background: {t_info_bg}; border: 1px solid {t_grid}; border-radius: 8px;">
        Changing <strong>{wif_feature}</strong> changes risk by <strong>{abs(delta):.1f}%</strong>.
    </div>
    """, unsafe_allow_html=True)

# 4. MODEL PERFORMANCE
st.markdown('<h2 class="section-header">📊 Model Performance Metrics</h2>', unsafe_allow_html=True)
best_metrics = metadata['metrics'][metadata['best_model_name']]
pm1, pm2, pm3, pm4 = st.columns(4)
with pm1: st.markdown(f'<div class="metric-card"><h3>Accuracy</h3><div class="value">{best_metrics["accuracy"]:.3f}</div></div>', unsafe_allow_html=True)
with pm2: st.markdown(f'<div class="metric-card"><h3>F1 Score</h3><div class="value">{best_metrics["f1"]:.3f}</div></div>', unsafe_allow_html=True)
with pm3: st.markdown(f'<div class="metric-card"><h3>Precision</h3><div class="value">{best_metrics["precision"]:.3f}</div></div>', unsafe_allow_html=True)
with pm4: st.markdown(f'<div class="metric-card"><h3>AUC-ROC</h3><div class="value">{best_metrics["auc"]:.3f}</div></div>', unsafe_allow_html=True)

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.markdown(f"""
<div style="text-align: center; color: {t_text}; opacity: 0.7; font-size: 0.85rem; padding: 1rem;">
    <strong>DiabetesCare AI</strong> — Built with Streamlit, XGBoost, and SHAP<br>
    ⚠️ This is an educational AI tool and should not be used as a substitute for professional medical diagnosis.
</div>
""", unsafe_allow_html=True)
