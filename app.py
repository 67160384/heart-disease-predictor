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
st.caption("แอปทำนายความเสี่ยงโรคหัวใจและหลอดเลือดด้วย Machine Learning")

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
    - **0 = No Cardiovascular Disease (ไม่พบความเสี่ยง)**
    - **1 = Cardiovascular Disease (มีความเสี่ยง)**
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

with st.expander("คำอธิบายตัวแปรที่ใช้ในแบบฟอร์ม"):
    st.markdown("""
    - **Age (years)** = อายุของผู้ใช้ หน่วยเป็นปี  
    - **Gender** = เพศ  
    - **Height (cm)** = ส่วนสูง หน่วยเซนติเมตร  
    - **Weight (kg)** = น้ำหนัก หน่วยกิโลกรัม  
    - **Systolic Blood Pressure (ap_hi)** = ความดันโลหิตตัวบน  
    - **Diastolic Blood Pressure (ap_lo)** = ความดันโลหิตตัวล่าง  
    - **Cholesterol** = ระดับคอเลสเตอรอล  
    - **Glucose** = ระดับน้ำตาลในเลือด  
    - **Smoke** = สูบบุหรี่หรือไม่  
    - **Alcohol intake** = ดื่มแอลกอฮอล์หรือไม่  
    - **Physically active** = มีการเคลื่อนไหวหรือออกกำลังกายสม่ำเสมอหรือไม่  
    """)

st.subheader("กรอกข้อมูลผู้ใช้")

with st.form("cardio_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        age_years = st.number_input(
            "Age (years) — อายุ (ปี)",
            min_value=1,
            max_value=120,
            value=55,
            help="กรอกอายุของผู้ใช้ หน่วยเป็นปี"
        )

        gender = st.selectbox(
            "Gender — เพศ",
            [1, 2],
            format_func=lambda x: "Female (หญิง)" if x == 1 else "Male (ชาย)",
            help="เลือกเพศของผู้ใช้"
        )

        height = st.number_input(
            "Height (cm) — ส่วนสูง (เซนติเมตร)",
            min_value=100,
            max_value=250,
            value=165,
            help="กรอกส่วนสูง หน่วยเซนติเมตร"
        )

        weight = st.number_input(
            "Weight (kg) — น้ำหนัก (กิโลกรัม)",
            min_value=20.0,
            max_value=300.0,
            value=72.0,
            help="กรอกน้ำหนัก หน่วยกิโลกรัม"
        )

    with c2:
        ap_hi = st.number_input(
            "Systolic Blood Pressure (ap_hi) — ความดันตัวบน",
            min_value=50,
            max_value=250,
            value=130,
            help="ค่าความดันโลหิตตัวบน เช่น 120 หรือ 130"
        )

        ap_lo = st.number_input(
            "Diastolic Blood Pressure (ap_lo) — ความดันตัวล่าง",
            min_value=30,
            max_value=200,
            value=85,
            help="ค่าความดันโลหิตตัวล่าง เช่น 80 หรือ 85"
        )

        cholesterol = st.selectbox(
            "Cholesterol — ระดับคอเลสเตอรอล",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Normal (ปกติ)",
                2: "Above normal (สูงกว่าปกติ)",
                3: "Well above normal (สูงมาก)"
            }[x],
            help="เลือกระดับคอเลสเตอรอลของผู้ใช้"
        )

        gluc = st.selectbox(
            "Glucose — ระดับน้ำตาลในเลือด",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Normal (ปกติ)",
                2: "Above normal (สูงกว่าปกติ)",
                3: "Well above normal (สูงมาก)"
            }[x],
            help="เลือกระดับน้ำตาลในเลือดของผู้ใช้"
        )

    with c3:
        smoke = st.selectbox(
            "Smoke — การสูบบุหรี่",
            [0, 1],
            format_func=lambda x: "No (ไม่สูบ)" if x == 0 else "Yes (สูบ)",
            help="ผู้ใช้สูบบุหรี่หรือไม่"
        )

        alco = st.selectbox(
            "Alcohol intake — การดื่มแอลกอฮอล์",
            [0, 1],
            format_func=lambda x: "No (ไม่ดื่ม)" if x == 0 else "Yes (ดื่ม)",
            help="ผู้ใช้ดื่มแอลกอฮอล์หรือไม่"
        )

        active = st.selectbox(
            "Physically active — การออกกำลังกาย/เคลื่อนไหวร่างกาย",
            [0, 1],
            format_func=lambda x: "No (ไม่ค่อยเคลื่อนไหว)" if x == 0 else "Yes (มีการเคลื่อนไหว/ออกกำลังกาย)",
            help="ผู้ใช้มีกิจกรรมทางกายหรือออกกำลังกายสม่ำเสมอหรือไม่"
        )

    submitted = st.form_submit_button("Predict / ทำนายผล")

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

    st.subheader("Prediction Result / ผลการทำนาย")

    if pred == 1:
        st.error("ผลทำนาย: **มีความเสี่ยงโรคหัวใจและหลอดเลือด**")
    else:
        st.success("ผลทำนาย: **ไม่พบความเสี่ยงสูงจากโมเดล**")

    st.metric("Probability of Disease / ความน่าจะเป็นของความเสี่ยง", f"{prob:.2%}")

    if prob >= 0.70:
        risk_level = "High (สูง)"
    elif prob >= 0.40:
        risk_level = "Moderate (ปานกลาง)"
    else:
        risk_level = "Low (ต่ำ)"

    st.metric("Estimated Risk Level / ระดับความเสี่ยง", risk_level)
    st.progress(min(max(prob, 0.0), 1.0))

    with st.expander("ดูค่าที่กรอก"):
        st.dataframe(input_df, use_container_width=True)