# =====================================================
# 1) ติดตั้งและ import library
# =====================================================
# ถ้าใช้ Colab/Jupyter และยังไม่ได้ติดตั้ง ให้รันบรรทัดนี้ก่อน
# !pip install scikit-learn pandas numpy joblib --quiet

import pandas as pd
import numpy as np
import joblib
import json
import os
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


# =====================================================
# 2) โหลดข้อมูล
# =====================================================
# ใช้ Path.cwd() เพราะรันใน notebook ได้ง่าย
BASE_DIR = Path.cwd()

# ถ้าไฟล์อยู่ในโฟลเดอร์หลัก ใช้อันนี้
data_path = BASE_DIR / "cardio_train.csv"

# ถ้าไฟล์อยู่ใน data/ ให้เปลี่ยนเป็น:
# data_path = BASE_DIR / "data" / "cardio_train.csv"

df = pd.read_csv(data_path, sep=";")

print("รูปร่างของข้อมูล:", df.shape)
print("\n5 แถวแรก:")
print(df.head())

print("\nจำนวน missing values:")
print(df.isnull().sum())


# =====================================================
# 3) เตรียมข้อมูล
# =====================================================
# dataset นี้ age เก็บเป็น "วัน" เราแปลงเป็น "ปี" เพิ่มให้อ่านง่าย
df["age_years"] = (df["age"] / 365.25).round(1)

# สร้าง BMI เพิ่ม
df["bmi"] = df["weight"] / ((df["height"] / 100) ** 2)

# X = ข้อมูล input
# y = คำตอบที่อยากให้โมเดลทำนาย
X = df.drop(columns=["id", "cardio"], errors="ignore")
y = df["cardio"]

feature_names = X.columns.tolist()

print("\nFeatures ที่ใช้:")
print(feature_names)

# แบ่ง train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nจำนวนข้อมูล train: {len(X_train)}")
print(f"จำนวนข้อมูล test: {len(X_test)}")


# =====================================================
# 4) สร้างโมเดลที่อยากเปรียบเทียบ
# =====================================================
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.05,
        random_state=42
    )
}


# =====================================================
# 5) train และเปรียบเทียบโมเดล
# =====================================================
results = []
trained_models = {}

print("\nเริ่ม train และเปรียบเทียบโมเดล...\n")

for model_name, model in models.items():
    print(f"กำลัง train: {model_name}")

    # Pipeline = รวม preprocessing + model ไว้ด้วยกัน
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # เติมค่าว่างถ้ามี
        ("scaler", StandardScaler()),                    # scale ข้อมูล
        ("model", model)                                 # โมเดล
    ])

    # train
    pipeline.fit(X_train, y_train)

    # predict
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # คำนวณ metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    # เก็บผล
    results.append({
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-score": round(f1, 4),
        "ROC-AUC": round(auc, 4)
    })

    trained_models[model_name] = pipeline

    print(f"Accuracy  = {acc:.4f}")
    print(f"Precision = {prec:.4f}")
    print(f"Recall    = {rec:.4f}")
    print(f"F1-score  = {f1:.4f}")
    print(f"ROC-AUC   = {auc:.4f}")
    print("-" * 50)

# สรุปผลเปรียบเทียบ
results_df = pd.DataFrame(results).sort_values(by="F1-score", ascending=False)

print("\nตารางเปรียบเทียบโมเดล:")
print(results_df.to_string(index=False))


# =====================================================
# 6) เลือกโมเดลที่ดีที่สุด
# =====================================================
best_model_name = results_df.iloc[0]["Model"]
best_pipeline = trained_models[best_model_name]

print("\nโมเดลที่ดีที่สุดคือ:", best_model_name)

best_pred = best_pipeline.predict(X_test)

print("\nรายงานผลละเอียดของโมเดลที่ดีที่สุด:")
print(classification_report(
    y_test,
    best_pred,
    target_names=["No Disease", "Disease"]
))


# =====================================================
# 7) ดูความสำคัญของตัวแปร
# =====================================================
final_model = best_pipeline.named_steps["model"]

if hasattr(final_model, "feature_importances_"):
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": final_model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    print("\nFeature Importance:")
    print(importance_df.to_string(index=False))

elif hasattr(final_model, "coef_"):
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": np.abs(final_model.coef_[0])
    }).sort_values(by="importance", ascending=False)

    print("\nFeature Importance (จากค่าสัมประสิทธิ์):")
    print(importance_df.to_string(index=False))

else:
    print("\nโมเดลนี้ไม่รองรับ feature importance แบบตรง ๆ")


# =====================================================
# 8) บันทึกโมเดล
# =====================================================
os.makedirs("model_artifacts", exist_ok=True)

joblib.dump(best_pipeline, "model_artifacts/heart_pipeline.pkl")

with open("model_artifacts/feature_names.json", "w", encoding="utf-8") as f:
    json.dump(feature_names, f, ensure_ascii=False, indent=2)

metadata = {
    "project_name": "Cardiovascular Disease Prediction",
    "selected_model": best_model_name,
    "accuracy": float(results_df.iloc[0]["Accuracy"]),
    "precision": float(results_df.iloc[0]["Precision"]),
    "recall": float(results_df.iloc[0]["Recall"]),
    "f1_score": float(results_df.iloc[0]["F1-score"]),
    "roc_auc": float(results_df.iloc[0]["ROC-AUC"]),
    "training_samples": len(X_train),
    "test_samples": len(X_test),
    "feature_names": feature_names,
    "all_model_results": results
}

with open("model_artifacts/model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print("\nบันทึกไฟล์สำเร็จแล้ว")
print("- model_artifacts/heart_pipeline.pkl")
print("- model_artifacts/feature_names.json")
print("- model_artifacts/model_metadata.json")


# =====================================================
# 9) ทดสอบโมเดลที่บันทึกไว้
# =====================================================
loaded_model = joblib.load("model_artifacts/heart_pipeline.pkl")

sample_input = pd.DataFrame([{
    "age": int(55 * 365.25),
    "gender": 1,
    "height": 165,
    "weight": 72,
    "ap_hi": 130,
    "ap_lo": 85,
    "cholesterol": 2,
    "gluc": 1,
    "smoke": 0,
    "alco": 0,
    "active": 1,
    "age_years": 55.0,
    "bmi": 72 / ((165 / 100) ** 2)
}])[feature_names]

pred = loaded_model.predict(sample_input)
prob = loaded_model.predict_proba(sample_input)

print("\nผลการทำนายตัวอย่าง:")
print("Prediction:", "Disease" if pred[0] == 1 else "No Disease")
print(f"Probability of Disease: {prob[0][1]*100:.2f}%")
print("\nโมเดลพร้อม deploy แล้ว ✓")