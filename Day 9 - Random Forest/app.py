import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl", "rb"))

st.title("Random Forest Prediction App")

feature1 = st.number_input("Feature 1")
feature2 = st.number_input("Feature 2")

if st.button("Predict"):
    prediction = model.predict([[feature1, feature2]])
    st.success(f"Prediction: {prediction[0]}")
