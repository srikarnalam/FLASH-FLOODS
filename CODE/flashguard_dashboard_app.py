import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import sys

# ---------------------------------------------------------
# FlashGuard | SIH 26192 - Flash Flood Prediction Prototype
# Replace the existing app/app.py with this file.
# ---------------------------------------------------------
st.set_page_config(
    page_title="FlashGuard | Flood Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "flashguard_rf.pkl"
DATA_PATH = BASE / "data" / "flash_flood_demo_dataset.csv"

sys.path.append(str(BASE))
from src.predict import predict_risk

RISK_ORDER = ["Low", "Moderate", "High", "Critical"]
RISK_META = {
    "Low":      {"emoji": "🟢", "color": "#22c55e", "advice": "Continue routine monitoring and check official local weather updates."},
    "Moderate": {"emoji": "🟡", "color": "#eab308", "advice": "Stay alert and monitor local advisories for changing conditions."},
    "High":     {"emoji": "🟠", "color": "#f97316", "advice": "Prepare a family communication plan and follow local authority guidance."},
    "Critical": {"emoji": "🔴", "color": "#ef4444", "advice": "Treat this model output as a serious demo signal. Follow official emergency instructions."},
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #071321; color: #eaf2fb; }
[data-testid="stSidebar"] { background: #0b1c2e; border-right: 1px solid #1c344b; }
[data-testid="stSidebar"] * { color: #eaf2fb !important; }
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1450px; }
.hero {
  padding: 28px 32px; border-radius: 22px; margin-bottom: 22px;
  background: radial-gradient(circle at 85% 20%, #167c91 0, transparent 30%),
              linear-gradient(120deg, #102b49, #0c5368 72%, #087e83);
  border: 1px solid #2b7182;
}
.hero-kicker { color: #9ee9e5; font-size: 12px; letter-spacing: 2px; font-weight: 800; }
.hero h1 { color: white; font-size: 42px; line-height: 1.1; margin: 8px 0; }
.hero p { color: #d6edf3; margin: 0; font-size: 15px; }
.metric-card {
  background: linear-gradient(145deg,#10263b,#0b1c2d);
  border: 1px solid #24445d; border-radius: 16px; padding: 17px 18px;
  min-height: 112px;
}
.metric-label { color: #9db5c9; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { color: #f4f8fc; font-size: 29px; font-weight: 800; margin-top: 7px; }
.metric-note { color: #91a9bd; font-size: 11px; margin-top: 2px; }
.section-title { color: #eaf4fb; font-size: 20px; font-weight: 800; margin: 12px 0 10px; }
.panel {
  background: #0c2033; border: 1px solid #1f3d55; border-radius: 16px;
  padding: 18px 20px; margin-bottom: 14px;
}
.muted { color: #9bb2c5; font-size: 13px; }
.pill { display:inline-block; padding:6px 12px; border-radius:30px; font-size:12px; font-weight:700; background:#17384d; color:#bdebf0; }
div.stButton > button[kind="primary"] {
  background: linear-gradient(90deg,#087e91,#12a6a0); border:0; color:white;
  border-radius:12px; min-height:48px; font-weight:800;
}
div.stButton > button { border-radius:10px; }
[data-testid="stMetric"] { background:#10263b; padding:14px; border:1px solid #24445d; border-radius:14px; }
[data-testid="stMetricLabel"] { color:#a9bfd0 !important; }
[data-testid="stMetricValue"] { color:#f4f8fc !important; }
hr { border-color:#24445d; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Sidebar navigation
with st.sidebar:
    st.markdown("## 🌊 FLASHGUARD")
    st.caption("SIH 26192 · Flash Flood Prediction")
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Live Prediction", "Risk Analytics", "Prediction History", "IBM Bob Workflow", "About & Limitations"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("**SYSTEM STATUS**")
    st.markdown('<span class="pill">● Prototype mode</span>', unsafe_allow_html=True)
    st.caption("Dataset: synthetic educational demo data")
    st.caption("Model: Random Forest classifier")
    st.markdown("---")
    st.caption("Predict Early. Warn Locally. Act Faster.")

# Hero
st.markdown("""
<div class="hero">
  <div class="hero-kicker">AI-POWERED DISASTER AWARENESS · SIH 26192</div>
  <h1>🌊 FlashGuard</h1>
  <p>Flash Flood Prediction & Early Warning Prototype</p>
  <p style="margin-top:12px;font-size:12px;color:#b8dce5">
    Environmental inputs → Machine learning → Risk category → Awareness guidance
  </p>
</div>
""", unsafe_allow_html=True)

try:
    df = load_data()
except Exception as e:
    df = None
    st.error(f"Could not load demo dataset: {e}")

# OVERVIEW
if page == "Overview":
    st.markdown('<div class="section-title">Command overview</div>', unsafe_allow_html=True)
    if df is not None:
        counts = df["risk_level"].value_counts()
        high_critical = int(counts.get("High", 0) + counts.get("Critical", 0))
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Demo observations", f"{len(df):,}", "Synthetic dataset records")
        with c2: metric_card("Input variables", "09", "Environmental features")
        with c3: metric_card("Risk categories", "04", "Low to Critical")
        with c4: metric_card("High + Critical", f"{high_critical:,}", "Demo records only")
        st.markdown('<div class="section-title">Risk distribution in demo dataset</div>', unsafe_allow_html=True)
        left, right = st.columns([1.15, 1])
        with left:
            risk_counts = counts.reindex(RISK_ORDER).fillna(0).astype(int)
            st.bar_chart(risk_counts, color="#16a6a1")
        with right:
            st.markdown('<div class="panel"><b>How to read this dashboard</b><p class="muted">This view summarizes the bundled synthetic dataset. It is not a live sensor feed and does not describe current flood conditions in any real location.</p><hr><b>Prototype workflow</b><p class="muted">1. Enter environmental conditions<br>2. Run the Random Forest model<br>3. Review predicted risk category and class probabilities<br>4. Use awareness guidance and consult official authorities</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Environmental indicators</div>', unsafe_allow_html=True)
        cols = ["rainfall_1h_mm", "rainfall_3h_mm", "rainfall_24h_mm", "river_level_m", "soil_moisture_pct"]
        avg = df.groupby("risk_level")[cols].mean().reindex(RISK_ORDER)
        st.bar_chart(avg)
    else:
        st.warning("Dataset unavailable. Check data/flash_flood_demo_dataset.csv.")

# LIVE PREDICTION
elif page == "Live Prediction":
    st.markdown('<div class="section-title">Environmental input console</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Enter sample or observed values to demonstrate the model. These values are not automatically collected from real sensors.</p>', unsafe_allow_html=True)
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**🌧️ Rainfall**")
            rain1 = st.number_input("Rainfall · 1 hour (mm)", 0.0, 150.0, 35.0, 1.0)
            rain3 = st.number_input("Rainfall · 3 hours (mm)", 0.0, 300.0, 75.0, 1.0)
            rain24 = st.number_input("Rainfall · 24 hours (mm)", 0.0, 700.0, 180.0, 5.0)
        with b:
            st.markdown("**🌡️ Weather & water**")
            humidity = st.slider("Humidity (%)", 25, 100, 78)
            temperature = st.slider("Temperature (°C)", 8, 45, 27)
            river = st.slider("River / water level (m)", 0.0, 10.0, 3.0, 0.1)
        with c:
            st.markdown("**⛰️ Ground conditions**")
            soil = st.slider("Soil moisture (%)", 5, 100, 60)
            elevation = st.slider("Elevation (m)", 5, 800, 180)
            drainage = st.slider("Drainage capacity (%)", 10, 95, 60)
        submitted = st.form_submit_button("🌊 ANALYZE FLOOD RISK", use_container_width=True)
    if submitted:
        values = {
            "rainfall_1h_mm": rain1, "rainfall_3h_mm": rain3, "rainfall_24h_mm": rain24,
            "humidity_pct": humidity, "temperature_c": temperature, "river_level_m": river,
            "soil_moisture_pct": soil, "elevation_m": elevation, "drainage_capacity_pct": drainage
        }
        try:
            model = load_model()
            label, probs = predict_risk(model, values)
            confidence = float(max(probs.values()))
            info = RISK_META.get(label, RISK_META["Moderate"])
            st.session_state.last_prediction = {"risk": label, "confidence": confidence, "probs": probs, "inputs": values}
            st.session_state.prediction_history.append({
                "Risk": label, "Model probability": confidence,
                "Rainfall 1h (mm)": rain1, "Rainfall 24h (mm)": rain24,
                "Water level (m)": river, "Soil moisture (%)": soil
            })
            st.session_state.prediction_history = st.session_state.prediction_history[-20:]
        except Exception as e:
            st.error(f"Prediction could not be completed. Check model and preprocessing files. Details: {e}")
    if "last_prediction" in st.session_state:
        result = st.session_state.last_prediction
        label = result["risk"]
        info = RISK_META.get(label, RISK_META["Moderate"])
        st.markdown("---")
        st.markdown('<div class="section-title">Model result</div>', unsafe_allow_html=True)
        r1, r2 = st.columns([1, 2])
        with r1:
            st.markdown(f"""
            <div class="panel" style="border-color:{info['color']}">
              <div class="muted">ESTIMATED RISK CATEGORY</div>
              <div style="font-size:30px;font-weight:800;color:{info['color']};margin:10px 0">{info['emoji']} {label.upper()}</div>
              <div class="muted">Model probability: {result['confidence']:.1%}</div>
            </div>""", unsafe_allow_html=True)
        with r2:
            st.markdown("**Probability by predicted class**")
            prob_df = pd.DataFrame({"Probability": result["probs"]})
            st.bar_chart(prob_df, color="#13aaa4")
            st.markdown(f'<div class="panel"><b>Awareness guidance</b><p class="muted">{info["advice"]}</p></div>', unsafe_allow_html=True)
        st.caption("Model probability is not a guarantee or a calibrated real-world flood probability. This is an educational prototype using synthetic demo data.")

# RISK ANALYTICS
elif page == "Risk Analytics":
    st.markdown('<div class="section-title">Risk analytics laboratory</div>', unsafe_allow_html=True)
    if df is not None:
        selected = st.multiselect("Filter risk categories", RISK_ORDER, default=RISK_ORDER)
        view = df[df["risk_level"].isin(selected)]
        x, y = st.columns(2)
        with x:
            st.markdown("**Rainfall profile by risk category**")
            rain_cols = ["rainfall_1h_mm", "rainfall_3h_mm", "rainfall_24h_mm"]
            st.bar_chart(view.groupby("risk_level")[rain_cols].mean().reindex(selected))
        with y:
            st.markdown("**Ground and water indicators**")
            other_cols = ["river_level_m", "soil_moisture_pct", "drainage_capacity_pct"]
            st.bar_chart(view.groupby("risk_level")[other_cols].mean().reindex(selected))
        st.markdown("**Dataset explorer**")
        st.dataframe(view.head(100), use_container_width=True, hide_index=True)
        st.caption(f"Showing up to 100 of {len(view):,} filtered synthetic records.")
    else:
        st.warning("Demo dataset not found.")

# HISTORY
elif page == "Prediction History":
    st.markdown('<div class="section-title">Session prediction history</div>', unsafe_allow_html=True)
    history = st.session_state.prediction_history
    if history:
        hist_df = pd.DataFrame(history)
        display_df = hist_df.copy()
        display_df["Model probability"] = display_df["Model probability"].map(lambda x: f"{x:.1%}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.markdown("**Risk categories generated in this session**")
        st.bar_chart(hist_df["Risk"].value_counts().reindex(RISK_ORDER).fillna(0), color="#13aaa4")
        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("No predictions yet. Open Live Prediction and run an analysis to populate this page.")

# IBM BOB
elif page == "IBM Bob Workflow":
    st.markdown('<div class="section-title">🤖 IBM Bob · Development workflow</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><b>IBM Bob supports the development process</b><p class="muted">IBM Bob is used as a development-time AI assistant for planning, coding support, testing, review and documentation. It is not the deployed flood-prediction model.</p></div>', unsafe_allow_html=True)
    steps = [
        ("01", "PLAN", "Understand SIH 26192 requirements and define the prototype architecture."),
        ("02", "BUILD", "Develop preprocessing, Random Forest prediction and Streamlit interface."),
        ("03", "TEST", "Check input handling, prediction flow and edge cases."),
        ("04", "REVIEW", "Review code quality, limitations and responsible-use messaging."),
        ("05", "DOCUMENT", "Prepare README, workflow notes and demo explanation.")
    ]
    for num, title, desc in steps:
        st.markdown(f'<div class="panel"><span class="pill">{num}</span> &nbsp; <b>{title}</b><p class="muted">{desc}</p></div>', unsafe_allow_html=True)
    st.info("For judging, show genuine IBM Bob session screenshots or artifacts only if your team actually generated and reviewed them.")

# ABOUT
else:
    st.markdown('<div class="section-title">About FlashGuard</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
    <h3>🎯 Problem</h3>
    <p class="muted">Flash floods can develop quickly after intense rainfall and changing environmental conditions. Communities need understandable information that supports awareness and preparedness.</p>
    <h3>💡 Proposed prototype</h3>
    <p class="muted">FlashGuard takes nine environmental features and demonstrates a Random Forest classification workflow that returns one of four categories: Low, Moderate, High or Critical.</p>
    <h3>⚙️ Technology stack</h3>
    <p class="muted">Python · Pandas · Scikit-learn · Random Forest · Streamlit · IBM Bob (development assistance)</p>
    <h3>🚀 Future scope</h3>
    <p class="muted">Validated historical datasets · Real-time weather APIs · IoT water-level sensors · GIS-based location view · Mobile notifications · Expert-reviewed thresholds and uncertainty analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    st.warning("IMPORTANT LIMITATION: The bundled dataset is synthetic/demo data for educational use. Do not present its model performance as real-world flood-prediction accuracy. This is not an official emergency-warning system. During real flood conditions, follow official weather and disaster-management authorities.")

st.markdown("---")
st.markdown('<p class="muted" style="text-align:center">FLASHGUARD · SIH 26192 · Predict Early. Warn Locally. Act Faster.</p>', unsafe_allow_html=True)
