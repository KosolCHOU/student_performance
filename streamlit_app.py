import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path("linear_regression_model.joblib")
SCALER_PATH = Path("scaler.joblib")

FEATURES = [
    "Hours Studied",
    "Previous Scores",
    "Extracurricular Activities",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]

st.set_page_config(page_title="Student Performance Predictor", layout="wide")

# ---- Custom CSS ----
st.markdown("""
<style>
.section {
    padding: 20px 25px;
    border-radius: 12px;
    background-color: #f7f7f9;
    border: 1px solid #e6e6ef;
    margin-bottom: 25px;
}
.metric-card {
    padding: 20px;
    background: #eef8ff;
    border-radius: 12px;
    border: 1px solid #cde7ff;
}
/* Prediction result card */
.prediction-card {
    padding: 28px 30px;
    border-radius: 18px;
    background: linear-gradient(135deg, #4f8dfd 0%, #8bc6ff 50%, #e0f4ff 100%);
    color: #0b2545;
    border: 2px solid #2e6fe3;
    box-shadow: 0 8px 20px -6px rgba(47,108,229,0.35);
    position: relative;
    overflow: hidden;
}
.prediction-card h2 {
    margin: 0 0 6px 0;
    font-size: 2.4rem;
    line-height: 1;
}
.prediction-sub {
    font-weight: 600;
    letter-spacing: .5px;
    opacity: .9;
}
.grade-badge {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 14px;
    font-size: .85rem;
    font-weight: 700;
    letter-spacing: .5px;
    background: #ffffff33;
    backdrop-filter: blur(4px);
    border: 1px solid #ffffff66;
    color: #0b2545;
    margin-top: 10px;
}
.badge-tier {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: .8rem;
    font-weight: 600;
    background: #ffffff22;
    backdrop-filter: blur(4px);
    border: 1px solid #ffffff55;
    color: #0b2545;
    margin-left: 10px;
}
.spark-bar {
    height: 10px;
    border-radius: 6px;
    background: linear-gradient(90deg,#ff6262,#ffa445,#ffe968,#7dd87d,#45b3ff,#6f6fff);
    margin-top: 14px;
    position: relative;
}
.spark-indicator {
    position: absolute;
    top: -4px;
    width: 12px;
    height: 18px;
    background: #0b2545;
    border: 2px solid #ffffff;
    border-radius: 4px;
    transform: translateX(-50%);
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error(f"Could not load required model/scaler: {e}")
    st.stop()

# ---- MAIN TITLE ----
st.title("📊 Student Performance Index Predictor")
st.write("Predict a student's performance using a trained Linear Regression model.")

# ---- SIDEBAR ----
st.sidebar.header("ℹ️ About this App")
st.sidebar.write("""
This tool predicts a **Performance Index** using a trained machine learning model.
Provide inputs or upload a CSV for batch processing.
""")

st.sidebar.subheader("📘 Required Feature Columns")
st.sidebar.code(", ".join(FEATURES))

# ---- TABS ----
tabs = st.tabs(["🎯 Single Prediction", "📂 Batch Prediction", "📈 Model Info"])

# ---------------- SINGLE PREDICTION ----------------
with tabs[0]:
    st.subheader("Enter Student Information")

    col1, col2, col3 = st.columns(3)
    hours_studied = col1.number_input("📘 Hours Studied", min_value=0.0, max_value=16.0, value=4.0, step=0.5)
    previous_scores = col2.number_input("📊 Previous Scores (0–100)", min_value=0.0, max_value=100.0, value=75.0)
    extracurricular = col3.selectbox("🎭 Extracurricular Activities", ["Yes", "No"]) == "Yes"

    col4, col5 = st.columns(2)
    sleep_hours = col4.number_input("😴 Sleep Hours", min_value=0.0, max_value=16.0, value=7.0, step=0.5)
    sample_papers = col5.number_input("📝 Sample Papers Practiced", min_value=0, max_value=300, value=10)

    predict_btn = st.button("🔮 Predict Performance Index", type="primary")

    st.markdown("</div>", unsafe_allow_html=True)

    if predict_btn:
        row = {
            "Hours Studied": hours_studied,
            "Previous Scores": previous_scores,
            "Extracurricular Activities": int(extracurricular),
            "Sleep Hours": sleep_hours,
            "Sample Question Papers Practiced": sample_papers,
        }
        df = pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)
        scaled = scaler.transform(df)
        pred = model.predict(scaled)[0]

        # Feature contribution (since model trained on standardized data)
        scaled_series = pd.Series(scaled[0], index=FEATURES)
        contributions = scaled_series * model.coef_
        contrib_df = (
            pd.DataFrame({"Feature": contributions.index, "Contribution": contributions.values})
            .assign(Abs=lambda d: d["Contribution"].abs())
            .sort_values("Abs", ascending=False)
        )
        # Grade thresholds (A–F) + qualitative label
        if pred >= 90:
            grade, label, grade_color = "A", "Excellent", "#2e9e5b"
        elif pred >= 80:
            grade, label, grade_color = "B", "Very Good", "#45b3ff"
        elif pred >= 70:
            grade, label, grade_color = "C", "Good", "#6f6fff"
        elif pred >= 60:
            grade, label, grade_color = "D", "Fair", "#ffa445"
        elif pred >= 50:
            grade, label, grade_color = "E", "Needs Improvement", "#ff6262"
        else:
            grade, label, grade_color = "F", "At Risk", "#b80000"

        pct_position = max(0,min(100,pred))  # clamp 0-100 for indicator position

        # Render prediction card
        st.markdown(
            f"""
            <div class='prediction-card'>
              <div class='prediction-sub'>Predicted Performance Index</div>
              <h2>{pred:.2f}</h2>
                            <div class='grade-badge' style='border-color:{grade_color};color:{grade_color};background:{grade_color}22'>Grade {grade} · {label}</div>
              <div class='spark-bar'>
                <div class='spark-indicator' style='left:{pct_position}%;'></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns([1,1])
        with col_a:
            st.write("### 🔍 Feature Contributions")
            st.caption("Higher absolute value indicates stronger influence (standardized scale).")
            st.dataframe(contrib_df.drop(columns="Abs"), hide_index=True)
        with col_b:
            st.write("### 📊 Contribution Chart")
            chart_df = contrib_df.set_index("Feature")["Contribution"]
            st.bar_chart(chart_df)

        st.success("Prediction generated successfully.")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- BATCH PREDICTION ----------------
with tabs[1]:
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.subheader("Upload a CSV for Batch Predictions")

    file = st.file_uploader("📂 Upload CSV file", type=["csv"])

    if file:
        try:
            df = pd.read_csv(file)
        except:
            st.error("❌ Unable to read CSV file")
            st.stop()

        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            if df["Extracurricular Activities"].dtype == object:
                df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"Yes": 1, "No": 0})

            scaled = scaler.transform(df[FEATURES])
            preds = model.predict(scaled)

            result = df.copy()
            result["Predicted Performance Index"] = preds

            st.write("### Preview:")
            st.dataframe(result)

            st.download_button(
                "⬇️ Download Results",
                result.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv"
            )

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- MODEL INFO ----------------
with tabs[2]:
    st.subheader("Model Coefficients")

    coef_df = pd.DataFrame({"Feature": FEATURES, "Coefficient": model.coef_})
    coef_df["Abs Impact"] = coef_df["Coefficient"].abs()
    coef_df = coef_df.sort_values("Abs Impact", ascending=False)

    st.dataframe(coef_df, hide_index=True)

    st.info(f"Model Intercept: {model.intercept_:.4f}")
