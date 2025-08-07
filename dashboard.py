import streamlit as st
import pandas as pd
import joblib

# Load model and encoder
model = joblib.load("churn_model.pkl")

# Page configuration
st.set_page_config(page_title="🌠 Customer Churn Prediction Dashboard", layout="centered")
st.title("🔮 Customer Churn Prediction Dashboard")
st.markdown("Predict if a customer is likely to churn based on their service usage.")

# User input collection
def user_input():
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 24)

    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
    total_charges = st.number_input("Total Charges", min_value=0.0, value=2500.0)

    data = {
        'gender': gender,
        'SeniorCitizen': senior,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    return pd.DataFrame([data])

# Predict button
input_df = user_input()
if st.button("Predict Churn"):
    try:
        processed = pd.get_dummies(input_df)

        # Align with model's expected input
        model_cols = joblib.load("model_columns.pkl")  # Save this from training script
        for col in model_cols:
            if col not in processed:
                processed[col] = 0
        processed = processed[model_cols]

        prediction = model.predict(processed)[0]
        proba = model.predict_proba(processed)[0][1]

        st.subheader("Result")
        if prediction == 1:
            st.error(f"❌ This customer is likely to churn. Probability: {proba:.2f}")
        else:
            st.success(f"✅ This customer is likely to stay. Probability: {1-proba:.2f}")
    except Exception as e:
        st.error(f"⚠️ Error during prediction: {str(e)}")
