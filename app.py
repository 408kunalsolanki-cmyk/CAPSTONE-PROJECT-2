import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --- STEP 1: CONFIGURATION ---
st.set_page_config(page_title="Insurance Prediction App", layout="wide")

# --- STEP 2: DATA LOADING & PREPROCESSING ---
@st.cache_data
def load_and_clean_data():
    # Load the dataset (Ensure 'data (3).csv' is in your GitHub repo/folder)
    df = pd.read_csv('data (3).csv')
    
    # Preprocessing
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
    df['Vehicle_Age'] = df['Vehicle_Age'].map({'< 1 Year': 0, '1-2 Year': 1, '> 2 Years': 2})
    df['Vehicle_Damage'] = df['Vehicle_Damage'].map({'Yes': 1, 'No': 0})

    # Drop ID as it's not a feature
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    return df

# --- STEP 3: MODEL TRAINING (Self-Contained) ---
@st.cache_resource
def train_model(df):
    X = df.drop('Response', axis=1)
    y = df['Response']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train Logistic Regression
    model = LogisticRegression(max_iter=2000)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler

# Load and train
try:
    data = load_and_clean_data()
    model, scaler = train_model(data)
except Exception as e:
    st.error(f"Error: {e}. Please ensure 'data (3).csv' is in the project folder.")
    st.stop()

# --- STEP 4: STREAMLIT UI ---
st.title("🚗 Customer Insurance Prediction")
st.write("Fill in the details below to predict if a customer is likely to purchase vehicle insurance.")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 90, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    driving_license = st.selectbox("Has Driving License?", ["Yes", "No"])
    region_code = st.number_input("Region Code", value=28)
    previously_insured = st.selectbox("Already Insured?", ["Yes", "No"])

with col2:
    v_age = st.selectbox("Vehicle Age", ["< 1 Year", "1-2 Year", "> 2 Years"])
    v_damage = st.selectbox("Ever Damaged Vehicle?", ["Yes", "No"])
    premium = st.number_input("Annual Premium Amount", value=30000)
    channel = st.number_input("Sales Channel ID", value=152)
    vintage = st.number_input("Days Associated (Vintage)", value=100)

# --- STEP 5: PREDICTION LOGIC ---
if st.button("Calculate Prediction"):
    # Convert UI inputs back to numeric format
    input_features = np.array([[
        1 if gender == "Male" else 0,
        age,
        1 if driving_license == "Yes" else 0,
        region_code,
        1 if previously_insured == "Yes" else 0,
        0 if v_age == "< 1 Year" else (1 if v_age == "1-2 Year" else 2),
        1 if v_damage == "Yes" else 0,
        premium,
        channel,
        vintage
    ]])

    # Scale the input
    input_scaled = scaler.transform(input_features)
    
    # Predict
    prediction = model.predict(input_scaled)

    st.divider()
    if prediction[0] == 1:
        st.success("🎯 Result: The customer is **INTERESTED** in the insurance.")
    else:
        st.warning("❌ Result: The customer is **NOT INTERESTED**.")
