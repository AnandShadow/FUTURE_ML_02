import streamlit as st
import pandas as pd
import joblib
import time

# Load model and encoder
model = joblib.load("churn_model.pkl")

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stButton > button {
        width: 100%;
        background-color: #4c00ff;
        color: white;
        border-radius: 20px;
        height: 3em;
        transition: all 0.3s ease-in-out;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(76, 0, 255, 0.4);
    }
    div[data-testid="stSelectbox"] {
        border-radius: 10px;
    }
    div[data-testid="stNumberInput"] {
        border-radius: 10px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 15px;
        margin: 20px 0;
        animation: glow 2s ease-in-out infinite alternate;
    }
    @keyframes glow {
        from {
            box-shadow: 0 0 10px -10px #4c00ff;
        }
        to {
            box-shadow: 0 0 20px -10px #4c00ff;
        }
    }
</style>
""", unsafe_allow_html=True)

# Page configuration
st.set_page_config(
    page_title="🌠 Customer Churn Prediction Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Header with animation effect
st.markdown("""
    <div style='text-align: center; padding: 20px;'>
        <h1 style='color: #4c00ff; text-shadow: 2px 2px 4px rgba(76, 0, 255, 0.3);'>
            🌌 Neural Churn Predictor AI
        </h1>
        <p style='color: #7c8db0; font-size: 1.2em;'>
            Powered by Advanced Machine Learning
        </p>
    </div>
""", unsafe_allow_html=True)

# User input collection
def user_input():
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 👤 Customer Profile")
        st.markdown("---")
        gender = st.selectbox("Gender 🧑", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen 👴", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Partner 👥", ["Yes", "No"])
        dependents = st.selectbox("Dependents 👨‍👩‍👧‍👦", ["Yes", "No"])
        tenure = st.slider("Tenure (months) ⏳", 0, 72, 24,
            help="How long has the customer been with the company?")
    
    with col2:
        st.markdown("### 📱 Phone Services")
        st.markdown("---")
        phone = st.selectbox("Phone Service 📞", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines 📞📞", ["Yes", "No", "No phone service"])

    st.markdown("### 🌐 Internet Services")
    st.markdown("---")
    
    col3, col4 = st.columns(2)
    with col3:
        internet_service = st.selectbox("Internet Service 🔌", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security 🔒", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup 💾", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection 🛡️", ["Yes", "No", "No internet service"])
    
    with col4:
        tech_support = st.selectbox("Tech Support 🛠️", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV 📺", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies 🎬", ["Yes", "No", "No internet service"])

    st.markdown("### 💼 Contract & Billing")
    st.markdown("---")
    
    col5, col6 = st.columns(2)
    with col5:
        contract = st.selectbox("Contract Type 📄", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing 📱", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method 💳", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    
    with col6:
        st.markdown("#### 💰 Charges")
        monthly_charges = st.number_input("Monthly Charges ($)", 
            min_value=0.0, value=70.0, 
            help="Monthly charges for services")
        total_charges = st.number_input("Total Charges ($)", 
            min_value=0.0, value=2500.0,
            help="Total charges accumulated since becoming a customer")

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
if st.button("🔮 Analyze Customer Churn Risk"):
    with st.spinner("🧠 Neural network processing..."):
        try:
            # Add artificial delay for futuristic effect
            time.sleep(1)
            
            processed = pd.get_dummies(input_df)

            # Align with model's expected input
            model_cols = joblib.load("model_columns.pkl")
            for col in model_cols:
                if col not in processed:
                    processed[col] = 0
            processed = processed[model_cols]

            prediction = model.predict(processed)[0]
            proba = model.predict_proba(processed)[0][1]

            # Display result with animation
            st.markdown("### 🎯 Analysis Results")
            
            # Progress bar animation
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
                time.sleep(0.01)
            progress_bar.empty()

            if prediction == 1:
                risk_level = "High Risk" if proba > 0.75 else "Moderate Risk"
                st.markdown(f"""
                    <div class="prediction-box" style="background-color: rgba(255, 68, 68, 0.1); border: 2px solid #ff4444;">
                        <h3 style="color: #ff4444;">⚠️ Customer Churn Alert</h3>
                        <p style="font-size: 1.2em;">Risk Level: {risk_level}</p>
                        <p style="font-size: 1.1em;">Churn Probability: {proba:.1%}</p>
                        <p>Immediate attention recommended to retain this customer.</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                loyalty_level = "Very Loyal" if proba < 0.25 else "Moderately Loyal"
                st.markdown(f"""
                    <div class="prediction-box" style="background-color: rgba(0, 255, 127, 0.1); border: 2px solid #00ff7f;">
                        <h3 style="color: #00ff7f;">✨ Customer Loyalty Detected</h3>
                        <p style="font-size: 1.2em;">Status: {loyalty_level}</p>
                        <p style="font-size: 1.1em;">Retention Probability: {(1-proba):.1%}</p>
                        <p>This customer shows strong signs of satisfaction with our services.</p>
                    </div>
                """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"⚠️ Analysis Error: {str(e)}")

# Add footer
st.markdown("""
    <div style='text-align: center; padding: 20px; color: #7c8db0;'>
        <p>🤖 Powered by Advanced Machine Learning | © 2025 Neural Churn Predictor</p>
    </div>
""", unsafe_allow_html=True)
