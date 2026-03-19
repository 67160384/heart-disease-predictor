from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cardiovascular Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# =====================================================
# path
# =====================================================
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "model_artifacts"

PIPELINE_PATH = ARTIFACT_DIR / "heart_pipeline.pkl"
FEATURES_PATH = ARTIFACT_DIR / "feature_names.json"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"


@st.cache_resource
def load_pipeline():
    return joblib.load(PIPELINE_PATH)


@st.cache_resource
def load_metadata():
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return feature_names, metadata


pipeline = load_pipeline()
feature_names, metadata = load_metadata()

selected_model = metadata.get("selected_model", "Unknown")
accuracy = metadata.get("accuracy", "-")
precision = metadata.get("precision", "-")
recall = metadata.get("recall", "-")
f1_score = metadata.get("f1_score", "-")
roc_auc = metadata.get("roc_auc", "-")
training_samples = metadata.get("training_samples", "-")
test_samples = metadata.get("test_samples", "-")

st.title("❤️ Cardiovascular Disease Prediction Web App")
st.caption("Machine Learning Classification for Cardiovascular Risk")

st.warning(
    "Disclaimer: แอปนี้ใช้เพื่อการศึกษาและคัดกรองเบื้องต้นเท่านั้น "
    "ไม่สามารถใช้แทนการวินิจฉัยของแพทย์ได้"
)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    แอปนี้ใช้โมเดล Machine Learning เพื่อช่วยประเมินว่า  
    **ผู้ใช้มีแนวโน้มเป็นโรคหัวใจและหลอดเลือดหรือไม่**

    ผลลัพธ์:
    - **0 = No Cardiovascular Disease**
    - **1 = Cardiovascular Disease**
    """)

with col2:
    st.info(
        f"โมเดลที่ใช้: **{selected_model}**\n\n"
        f"Train samples: **{training_samples}**\n\n"
        f"Test samples: **{test_samples}**"
    )

with st.expander("ดูผลประเมินโมเดล"):
    st.write({
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1_score,
        "ROC-AUC": roc_auc
    })

st.subheader("กรอกข้อมูลผู้ใช้")

with st.form("cardio_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        age_years = st.number_input("Age (years)", min_value=1, max_value=120, value=55)
        gender = st.selectbox("Gender", [1, 2], format_func=lambda x: "Female" if x == 1 else "Male")
        height = st.number_input("Height (cm)", min_value=100, max_value=250, value=165)
        weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=72.0)

    with c2:
        ap_hi = st.number_input("Systolic Blood Pressure (ap_hi)", min_value=50, max_value=250, value=130)
        ap_lo = st.number_input("Diastolic Blood Pressure (ap_lo)", min_value=30, max_value=200, value=85)
        cholesterol = st.selectbox(
            "Cholesterol",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Normal",
                2: "Above normal",
                3: "Well above normal"
            }[x]
        )
        gluc = st.selectbox(
            "Glucose",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Normal",
                2: "Above normal",
                3: "Well above normal"
            }[x]
        )

    with c3:
        smoke = st.selectbox("Smoke", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        alco = st.selectbox("Alcohol intake", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        active = st.selectbox("Physically active", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

    submitted = st.form_submit_button("Predict")

if submitted:
    age = int(age_years * 365.25)
    bmi = float(weight) / ((float(height) / 100) ** 2)

    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "height": height,
        "weight": weight,
        "ap_hi": ap_hi,
        "ap_lo": ap_lo,
        "cholesterol": cholesterol,
        "gluc": gluc,
        "smoke": smoke,
        "alco": alco,
        "active": active,
        "age_years": round(float(age_years), 1),
        "bmi": round(bmi, 2)
    }])

    input_df = input_df[feature_names]

    pred = int(pipeline.predict(input_df)[0])
    prob = float(pipeline.predict_proba(input_df)[0][1])

    st.subheader("Prediction Result")

    if pred == 1:
        st.error("ผลทำนาย: **มีความเสี่ยงโรคหัวใจและหลอดเลือด**")
    else:
        st.success("ผลทำนาย: **ไม่พบความเสี่ยงสูงจากโมเดล**")

    st.metric("Probability of Disease", f"{prob:.2%}")

    if prob >= 0.70:
        risk_level = "High"
    elif prob >= 0.40:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    st.metric("Estimated Risk Level", risk_level)
    st.progress(min(max(prob, 0.0), 1.0))

    with st.expander("ดูค่าที่กรอก"):
        st.dataframe(input_df, use_container_width=True)