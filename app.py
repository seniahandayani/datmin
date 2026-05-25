import streamlit as st
import pickle
import numpy as np

# Load model & scaler
model_lr  = pickle.load(open('model_linear_regression.pkl', 'rb'))
scaler_lr = pickle.load(open('scaler_lr.pkl', 'rb'))
model_nb  = pickle.load(open('model_naive_bayes_smote.pkl', 'rb'))
scaler_nb = pickle.load(open('scaler_nb.pkl', 'rb'))

st.title("🏥 Sistem Prediksi Pasien - RS Sehat Sentosa")

halaman = st.sidebar.selectbox("Pilih Halaman", [
    "Prediksi Glucose (Linear Regression)",
    "Klasifikasi Diabetes (Naive Bayes)"
])

# ── Halaman 1: Linear Regression 
if halaman == "Prediksi Glucose (Linear Regression)":
    st.header("📈 Prediksi Kadar Glukosa Pasien")

    Age           = st.number_input("Age", 0, 120, 40)
    Pregnancies   = st.number_input("Pregnancies", 0, 20, 2)
    BMI           = st.number_input("BMI", 0.0, 6000.0, 2500.0)
    BloodPressure = st.number_input("Blood Pressure", 0.0, 2000.0, 700.0)
    HbA1c         = st.number_input("HbA1c", 0.0, 200.0, 50.0)
    LDL           = st.number_input("LDL", 0.0, 3000.0, 1000.0)
    HDL           = st.number_input("HDL", 0.0, 2000.0, 500.0)
    Triglycerides = st.number_input("Triglycerides", 0.0, 5000.0, 1500.0)
    WaistCirc     = st.number_input("Waist Circumference", 0.0, 2000.0, 900.0)
    HipCirc       = st.number_input("Hip Circumference", 0.0, 2000.0, 1000.0)
    WHR           = st.number_input("WHR", 0.0, 200.0, 85.0)
    FamilyHistory = st.selectbox("Family History", [0, 1])
    DietType      = st.selectbox("Diet Type", [0, 1, 2])
    Hypertension  = st.selectbox("Hypertension", [0, 1])
    MedicationUse = st.selectbox("Medication Use", [0, 1])

    if st.button("Prediksi Glucose"):
        input_data = np.array([[Age, Pregnancies, BMI, BloodPressure, HbA1c,
                                LDL, HDL, Triglycerides, WaistCirc, HipCirc,
                                WHR, FamilyHistory, DietType,
                                Hypertension, MedicationUse]])
        input_scaled = scaler_lr.transform(input_data)
        hasil = model_lr.predict(input_scaled)
        st.success(f"Prediksi Kadar Glukosa: {hasil[0]:.2f}")

# ── Halaman 2: Naive Bayes 
elif halaman == "Klasifikasi Diabetes (Naive Bayes)":
    st.header("🩺 Klasifikasi Risiko Diabetes Pasien")

    Age           = st.number_input("Age", 0, 120, 40)
    Pregnancies   = st.number_input("Pregnancies", 0, 20, 2)
    BMI           = st.number_input("BMI", 0.0, 6000.0, 2500.0)
    Glucose       = st.number_input("Glucose", 0.0, 3000.0, 1000.0)
    BloodPressure = st.number_input("Blood Pressure", 0.0, 2000.0, 700.0)
    HbA1c         = st.number_input("HbA1c", 0.0, 200.0, 50.0)
    LDL           = st.number_input("LDL", 0.0, 3000.0, 1000.0)
    HDL           = st.number_input("HDL", 0.0, 2000.0, 500.0)
    Triglycerides = st.number_input("Triglycerides", 0.0, 5000.0, 1500.0)
    WaistCirc     = st.number_input("Waist Circumference", 0.0, 2000.0, 900.0)
    HipCirc       = st.number_input("Hip Circumference", 0.0, 2000.0, 1000.0)
    WHR           = st.number_input("WHR", 0.0, 200.0, 85.0)
    FamilyHistory = st.selectbox("Family History", [0, 1])
    DietType      = st.selectbox("Diet Type", [0, 1, 2])
    Hypertension  = st.selectbox("Hypertension", [0, 1])
    MedicationUse = st.selectbox("Medication Use", [0, 1])

    if st.button("Klasifikasi"):
        input_data = np.array([[Age, Pregnancies, BMI, Glucose, BloodPressure,
                                HbA1c, LDL, HDL, Triglycerides, WaistCirc,
                                HipCirc, WHR, FamilyHistory, DietType,
                                Hypertension, MedicationUse]])
        input_scaled = scaler_nb.transform(input_data)
        hasil = model_nb.predict(input_scaled)
        label = "🔴 Diabetes" if hasil[0] == 1 else "🟢 Non-Diabetes"
        st.success(f"Hasil Klasifikasi: {label}")