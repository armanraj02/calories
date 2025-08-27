
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.title('Calories Burnt Prediction')
st.write('Enter the details below to predict calories burnt:')

# Input fields (update according to your model features)

# Use only the 5 features most likely used for training
age = st.number_input('Age', min_value=1, max_value=100, value=25)
height = st.number_input('Height (cm)', min_value=50, max_value=250, value=170)
weight = st.number_input('Weight (kg)', min_value=10, max_value=200, value=70)
duration = st.number_input('Duration (min)', min_value=1, max_value=300, value=30)
heart_rate = st.number_input('Heart Rate', min_value=40, max_value=220, value=100)

# Prepare input for model (order must match training)
input_data = np.array([[age, height, weight, duration, heart_rate]])

try:
    model = joblib.load('calories_model.pkl')
    scaler = joblib.load('scaler.pkl')
    input_scaled = scaler.transform(input_data)
    if st.button('Predict'):
        prediction = model.predict(input_scaled)
        st.success(f'Estimated Calories Burnt: {prediction[0]:.2f}')
except Exception as e:
    st.error(f'Model or scaler file not found or error loading model.\nError details: {e}')
