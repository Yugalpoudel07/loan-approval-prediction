"""
app.py
======
Streamlit web app for Loan Approval Prediction.

The user fills in the applicant details, and the app shows
if the loan is likely to be Approved or Not Approved.

Files needed in this folder:
  model.pkl   → trained Decision Tree model (saved from notebook.ipynb)
  scaler.pkl  → StandardScaler used in training

Run with:
  streamlit run app.py
"""

import os
import pickle
import pandas as pd
import streamlit as st

# ── Page Setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦")

st.title("🏦 Loan Approval Prediction")
st.write("Fill in the details of the applicant and click **Predict**.")


# ── Load the saved model and scaler ───────────────────────────────────────────
# the folder where this app.py file is
# (Streamlit Cloud runs the app from the main repo folder, not from app/,
#  so we build the full path to the .pkl files)
APP_FOLDER = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(APP_FOLDER, "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(APP_FOLDER, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)


# ── User Inputs ───────────────────────────────────────────────────────────────
# two columns so the form looks clean
col1, col2 = st.columns(2)

with col1:
    married = st.selectbox("Married", ["Yes", "No"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    credit_history = st.selectbox("Credit History", ["Good (1)", "Bad (0)"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

with col2:
    applicant_income = st.number_input("Applicant Income (monthly)", min_value=0, value=5000, step=500)
    coapplicant_income = st.number_input("Co-applicant Income (monthly)", min_value=0, value=0, step=500)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=1, value=120, step=10)


# ── Prediction ────────────────────────────────────────────────────────────────
if st.button("Predict"):

    # 1. Create the same new features as in the notebook
    total_income = applicant_income + coapplicant_income

    if total_income == 0:
        st.error("Total income cannot be 0. Please enter the income.")
        st.stop()

    loan_income_ratio = loan_amount * 1000 / total_income

    # 2. Change the text inputs to numbers (same encoding as the notebook)
    married_value = 1 if married == "Yes" else 0
    education_value = 1 if education == "Graduate" else 0
    credit_value = 1.0 if credit_history == "Good (1)" else 0.0

    # one-hot encoding for Property Area
    rural = 1 if property_area == "Rural" else 0
    semiurban = 1 if property_area == "Semiurban" else 0
    urban = 1 if property_area == "Urban" else 0

    # 3. Put everything in a DataFrame (same columns and order as training)
    new_applicant = pd.DataFrame({
        'Married': [married_value],
        'Education': [education_value],
        'LoanAmount': [loan_amount],
        'Credit_History': [credit_value],
        'TotalIncome': [total_income],
        'Loan_Income_Ratio': [loan_income_ratio],
        'Property_Area_Rural': [rural],
        'Property_Area_Semiurban': [semiurban],
        'Property_Area_Urban': [urban]
    })

    # 4. Scale and predict
    new_scaled = scaler.transform(new_applicant)
    prediction = model.predict(new_scaled)[0]
    probability = model.predict_proba(new_scaled)[0][1]   # chance of approval

    # 5. Show the result
    st.subheader("Result")

    if prediction == 1:
        st.success(f"✅ Loan Approved  (chance of approval: {probability * 100:.1f}%)")
    else:
        st.error(f"❌ Loan Not Approved  (chance of approval: {probability * 100:.1f}%)")

    # show the values the model used
    st.write("**Values used by the model:**")
    st.write(f"Total Income: {total_income}")
    st.write(f"Loan / Income ratio: {loan_income_ratio:.1f} months of income")


# ── Footer ────────────────────────────────────────────────────────────────────
st.caption("Model: Decision Tree (tuned with GridSearchCV) • CV accuracy about 80%")
