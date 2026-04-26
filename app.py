"""
Hospital Billing Management System
Streamlit Web App — run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hospital Billing System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 { font-family: 'DM Serif Display', serif; }



.metric-card {
    background: white;
    border-radius: 16px;
    padding: 20px 24px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    border-left: 5px solid #2563eb;
    margin-bottom: 12px;
}

.metric-card.green  { border-left-color: #16a34a; }
.metric-card.amber  { border-left-color: #d97706; }
.metric-card.red    { border-left-color: #dc2626; }

.metric-card h4 { margin: 0 0 4px; font-size: 0.78rem; color: #6b7280; text-transform: uppercase; letter-spacing: .05em; }
.metric-card .value { font-size: 1.6rem; font-weight: 700; color: #111827; }
.metric-card .sub   { font-size: 0.8rem; color: #9ca3af; }

.predict-box {
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
    border-radius: 20px;
    padding: 32px;
    color: white;
    text-align: center;
    margin-top: 8px;
}
.predict-box .amount { font-size: 3rem; font-weight: 800; letter-spacing: -1px; }
.predict-box .label  { font-size: 0.9rem; opacity: 0.75; margin-bottom: 4px; }
.predict-box .model-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.78rem;
    margin-top: 12px;
}

.section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.5rem;
    color: #1e3a5f;
    margin: 24px 0 12px;
}

.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}
.badge-blue  { background:#dbeafe; color:#1d4ed8; }
.badge-green { background:#dcfce7; color:#15803d; }
.badge-amber { background:#fef3c7; color:#b45309; }

.stButton>button {
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 14px 0;
    font-size: 1rem;
    font-weight: 600;
    width: 100%;
    cursor: pointer;
    transition: opacity .2s;
}
.stButton>button:hover { opacity: 0.88; color: white; }

div[data-testid="stSidebar"] {
    background: #1e3a5f;
}
div[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
div[data-testid="stSidebar"] .stSelectbox label,
div[data-testid="stSidebar"] .stSlider label { color: #94a3b8 !important; }
</style>
""", unsafe_allow_html=True)


# ── Load models ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open('models.pkl', 'rb') as f:
        models = pickle.load(f)
    with open('results.pkl', 'rb') as f:
        results = pickle.load(f)
    return models, results

@st.cache_data
def load_data():
    return pd.read_csv('hospital_billing.csv')

models, results = load_models()
df = load_data()

MODEL_NAMES = list(models.keys())
SHORT_NAMES = {
    'Linear Regression': 'Linear Regression',
    'KNN': 'K-Nearest Neighbors',
    'Gradient Boosting (XGBoost-equivalent)': 'Gradient Boosting',
}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 HospitalBill ML")
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio("", ["🔮 Predict Charges", "📊 Model Comparison", "🗂 Data Explorer"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### Model Selection")
    selected_model_key = st.selectbox(
        "Choose ML Model",
        MODEL_NAMES,
        format_func=lambda x: SHORT_NAMES.get(x, x)
    )
    r2 = results[selected_model_key]['R2']
    mae = results[selected_model_key]['MAE']
    st.markdown(f"""
    **Active Model Stats**
    - R² Score: `{r2:.4f}`
    - MAE: `₹{mae:,.0f}`
    """)
    st.markdown("---")
    st.caption("Built by Anshuman Kumar Soni")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Predict
# ══════════════════════════════════════════════════════════════════════════════
if "Predict" in page:
    st.markdown("<h1>Insurance Cost Predictor</h1>", unsafe_allow_html=True)
    st.markdown("Enter patient details below to estimate insurance billing charges.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 👤 Patient Demographics")
        age = st.slider("Age", 18, 84, 40)
        gender = st.selectbox("Gender", ["male", "female"])
        bmi = st.slider("BMI", 15.0, 55.0, 27.0, 0.1)
        children = st.slider("Number of Children", 0, 4, 0)
        region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    with col2:
        st.markdown("#### 🩺 Clinical Factors")
        smoker = st.toggle("Smoker")
        diabetes = st.toggle("Diabetes")
        hypertension = st.toggle("Hypertension")
        admission_type = st.selectbox("Admission Type", ["elective", "urgent", "emergency"])
        los = st.slider("Length of Stay (days)", 1, 20, 5)

    with col3:
        st.markdown("#### 🔮 Prediction")
        st.markdown("<br>", unsafe_allow_html=True)

        input_df = pd.DataFrame([{
            'age': age,
            'gender': gender,
            'bmi': bmi,
            'children': children,
            'smoker': int(smoker),
            'region': region,
            'diabetes': int(diabetes),
            'hypertension': int(hypertension),
            'admission_type': admission_type,
            'length_of_stay': los,
        }])

        pipe = models[selected_model_key]
        prediction = pipe.predict(input_df)[0]

        # Risk level
        if prediction < 20000:
            risk, risk_color = "Low Risk", "#16a34a"
        elif prediction < 35000:
            risk, risk_color = "Moderate Risk", "#d97706"
        else:
            risk, risk_color = "High Risk", "#dc2626"

        st.markdown(f"""
        <div class="predict-box">
            <div class="label">Estimated Insurance Charges</div>
            <div class="amount">₹{prediction:,.0f}</div>
            <div style="font-size:0.85rem; margin-top:8px; opacity:0.8;">
                Risk Level: <strong style="color:{'#86efac' if risk=='Low Risk' else '#fcd34d' if 'Moderate' in risk else '#fca5a5'}">{risk}</strong>
            </div>
            <div class="model-tag">via {SHORT_NAMES.get(selected_model_key, selected_model_key)}</div>
        </div>
        """, unsafe_allow_html=True)

        # Key factors
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Key Cost Drivers**")
        factors = []
        if smoker:      factors.append(("🚬 Smoker", "high"))
        if age > 55:    factors.append(("👴 Senior Age", "moderate"))
        if bmi > 30:    factors.append(("⚖️ High BMI", "moderate"))
        if hypertension: factors.append(("💊 Hypertension", "moderate"))
        if diabetes:    factors.append(("🩸 Diabetes", "moderate"))
        if admission_type == "emergency": factors.append(("🚨 Emergency Admission", "high"))
        if los > 10:    factors.append((f"🛏 Long Stay ({los}d)", "moderate"))

        if not factors:
            st.success("✅ No major risk factors detected.")
        for label, level in factors:
            color = "#fef2f2" if level == "high" else "#fffbeb"
            border = "#dc2626" if level == "high" else "#d97706"
            st.markdown(
                f'<div style="background:{color};border-left:3px solid {border};'
                f'padding:6px 10px;border-radius:6px;margin:4px 0;font-size:0.85rem;">'
                f'{label}</div>',
                unsafe_allow_html=True
            )

    # Stats row
    st.markdown("---")
    st.markdown("#### 📊 Dataset Statistics")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><h4>Total Records</h4><div class="value">{len(df):,}</div><div class="sub">training samples</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card green"><h4>Avg Charges</h4><div class="value">₹{df.insurance_charges.mean():,.0f}</div><div class="sub">across dataset</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card amber"><h4>Smoker Premium</h4><div class="value">~₹15,000</div><div class="sub">estimated uplift</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><h4>Best Model R²</h4><div class="value">{max(r["R2"] for r in results.values()):.3f}</div><div class="sub">prediction accuracy</div></div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
elif "Comparison" in page:
    st.markdown("<h1>Model Performance Comparison</h1>", unsafe_allow_html=True)
    st.markdown("Evaluating **Linear Regression**, **KNN**, and **Gradient Boosting** on the hospital billing dataset.")

    # Metrics table
    rows = []
    for name, metrics in results.items():
        rows.append({
            'Model': SHORT_NAMES.get(name, name),
            'R² Score': f"{metrics['R2']:.4f}",
            'MAE (₹)': f"{metrics['MAE']:,.0f}",
            'RMSE (₹)': f"{metrics['RMSE']:,.0f}",
        })

    result_df = pd.DataFrame(rows)
    st.dataframe(result_df, use_container_width=True, hide_index=True)

    # Visual bars
    st.markdown("#### R² Score — Higher is Better")
    for name, metrics in results.items():
        short = SHORT_NAMES.get(name, name)
        r2 = metrics['R2']
        bar_w = int(r2 * 100)
        color = "#2563eb" if r2 == max(r["R2"] for r in results.values()) else "#93c5fd"
        st.markdown(f"""
        <div style="margin:8px 0">
            <div style="font-size:0.85rem;font-weight:600;margin-bottom:4px;">{short}</div>
            <div style="background:#e5e7eb;border-radius:999px;height:24px;position:relative;">
                <div style="background:{color};width:{bar_w}%;height:100%;border-radius:999px;
                     display:flex;align-items:center;padding-left:12px;color:white;font-size:0.8rem;font-weight:600;">
                    {r2:.4f}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### MAE — Lower is Better")
    max_mae = max(r["MAE"] for r in results.values())
    for name, metrics in results.items():
        short = SHORT_NAMES.get(name, name)
        mae = metrics['MAE']
        bar_w = int((mae / max_mae) * 100)
        color = "#dc2626" if mae == max_mae else "#2563eb"
        st.markdown(f"""
        <div style="margin:8px 0">
            <div style="font-size:0.85rem;font-weight:600;margin-bottom:4px;">{short}</div>
            <div style="background:#e5e7eb;border-radius:999px;height:24px;position:relative;">
                <div style="background:{color};width:{bar_w}%;height:100%;border-radius:999px;
                     display:flex;align-items:center;padding-left:12px;color:white;font-size:0.8rem;font-weight:600;">
                    ₹{mae:,.0f}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 💡 Interpretation")
    best = max(results, key=lambda k: results[k]['R2'])
    st.info(f"""
    **Winner: {SHORT_NAMES.get(best, best)}** with R² = {results[best]['R2']:.4f}

    - **Linear Regression** performs best here because the billing formula has strong linear relationships (age, BMI, smoker status all add linearly to cost).
    - **Gradient Boosting** is a close second — excellent for non-linear patterns and real-world data with noise.
    - **KNN** struggles with high-dimensional data and is sensitive to irrelevant features, hence lower accuracy.
    """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Data Explorer
# ══════════════════════════════════════════════════════════════════════════════
elif "Explorer" in page:
    st.markdown("<h1>Data Explorer</h1>", unsafe_allow_html=True)
    st.markdown(f"Browsing **{len(df):,}** hospital billing records.")

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        age_range = st.slider("Age Range", 18, 84, (18, 84))
    with col2:
        smoker_filter = st.multiselect("Smoker", [0, 1], default=[0, 1], format_func=lambda x: "Yes" if x else "No")
    with col3:
        admission_filter = st.multiselect("Admission Type", df.admission_type.unique().tolist(), default=df.admission_type.unique().tolist())

    filtered = df[
        df.age.between(*age_range) &
        df.smoker.isin(smoker_filter) &
        df.admission_type.isin(admission_filter)
    ]

    st.markdown(f"**{len(filtered):,}** records match filters.")

    # Summary stats
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Avg Charges", f"₹{filtered.insurance_charges.mean():,.0f}")
    with c2:
        st.metric("Max Charges", f"₹{filtered.insurance_charges.max():,.0f}")
    with c3:
        st.metric("Min Charges", f"₹{filtered.insurance_charges.min():,.0f}")

    st.dataframe(
        filtered.style.format({'insurance_charges': '₹{:,.2f}', 'bmi': '{:.1f}'}),
        use_container_width=True,
        height=400
    )

    # Distribution by admission type
    st.markdown("#### Avg Charges by Admission Type")
    grp = df.groupby('admission_type')['insurance_charges'].mean().sort_values(ascending=False)
    for atype, val in grp.items():
        bar_w = int((val / grp.max()) * 100)
        st.markdown(f"""
        <div style="margin:8px 0">
            <div style="font-size:0.85rem;font-weight:600;margin-bottom:4px;text-transform:capitalize;">{atype}</div>
            <div style="background:#e5e7eb;border-radius:999px;height:22px;">
                <div style="background:#2563eb;width:{bar_w}%;height:100%;border-radius:999px;
                     display:flex;align-items:center;padding-left:10px;color:white;font-size:0.78rem;font-weight:600;">
                    ₹{val:,.0f}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### Charges by Region")
    grp2 = df.groupby('region')['insurance_charges'].mean().sort_values(ascending=False)
    for region_name, val in grp2.items():
        bar_w = int((val / grp2.max()) * 100)
        st.markdown(f"""
        <div style="margin:8px 0">
            <div style="font-size:0.85rem;font-weight:600;margin-bottom:4px;text-transform:capitalize;">{region_name}</div>
            <div style="background:#e5e7eb;border-radius:999px;height:22px;">
                <div style="background:#16a34a;width:{bar_w}%;height:100%;border-radius:999px;
                     display:flex;align-items:center;padding-left:10px;color:white;font-size:0.78rem;font-weight:600;">
                    ₹{val:,.0f}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
