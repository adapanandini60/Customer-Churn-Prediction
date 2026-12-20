
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/churn_model.pkl")

# Load scaler
scaler = joblib.load("models/scaler.pkl")

# Load feature columns
feature_columns = joblib.load("models/feature_columns.pkl")

# App title
st.title("Customer Churn Prediction")

st.write(
    "Predict whether a customer will leave the telecom company."
)

st.header("Enter Customer Details")

# Customer inputs
gender = st.selectbox("Gender", ["Female", "Male"])

senior = st.selectbox("Senior Citizen", [0, 1])

partner = st.selectbox("Partner", ["Yes", "No"])

dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.slider("Tenure (Months)", 0, 72, 12)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=150.0,
    value=50.0
)

total_charges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=500.0
)

phone_service = st.selectbox("Phone Service", ["Yes", "No"])

multiple_lines = st.selectbox(
    "Multiple Lines",
    ["Yes", "No", "No phone service"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

online_backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device_protection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

tech_support = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

streaming_tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

streaming_movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless_billing = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

# Prediction button
if st.button("Predict Customer Churn"):

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    # Create customer dataframe
    customer_df = pd.DataFrame([customer_data])

    # Create encoded dataframe with training columns
    customer_encoded = pd.DataFrame(
        0,
        index=[0],
        columns=feature_columns
    )

    # Encode categorical values using training column names
    for column in customer_data:
        for feature in feature_columns:
            prefix = column + "_"

            if feature.startswith(prefix):
                category = feature[len(prefix):]

                if str(customer_data[column]) == category:
                    customer_encoded.loc[0, feature] = 1

    # Scale customer data
    customer_scaled = scaler.transform(customer_encoded)

    # Predict churn
    prediction = model.predict(customer_scaled)

    # Calculate probability
    probability = model.predict_proba(customer_scaled)

    churn_index = list(model.classes_).index("Yes")

    churn_probability = probability[0][churn_index] * 100

    # Display results
    st.subheader("Prediction Result")

    st.write(
        "Churn Probability:",
        f"{churn_probability:.2f}%"
    )

    if prediction[0] == "Yes":
        st.error("Customer is likely to Churn!")
    else:
        st.success("Customer is likely to Stay!")
