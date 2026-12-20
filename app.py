import streamlit as st
import pandas as pd
import joblib

# Load saved model
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "house_price_model.pkl")

model = joblib.load(model_path)

# App title
st.title("🏠 House Price Prediction")
st.write("Enter house details to predict the house price.")

# Input fields
MedInc = st.number_input("Median Income", min_value=0.1, value=5.0)
HouseAge = st.number_input("House Age", min_value=1.0, value=20.0)
AveRooms = st.number_input("Average Rooms", min_value=0.1, value=5.0)
AveBedrms = st.number_input("Average Bedrooms", min_value=0.1, value=1.0)
Population = st.number_input("Population", min_value=1.0, value=1000.0)
AveOccup = st.number_input("Average Occupancy", min_value=0.1, value=3.0)
Latitude = st.number_input("Latitude", value=34.0)
Longitude = st.number_input("Longitude", value=-118.0)

# Prediction button
if st.button("Predict House Price"):

    # Feature engineering
    Bedroom_Ratio = AveBedrms / AveRooms
    Rooms_Per_Person = AveRooms / AveOccup
    Income_Per_Room = MedInc / AveRooms

    # Create input dataframe
    input_data = pd.DataFrame([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude,
        Bedroom_Ratio,
        Rooms_Per_Person,
        Income_Per_Room
    ]], columns=[
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
        "Bedroom_Ratio",
        "Rooms_Per_Person",
        "Income_Per_Room"
    ])

    # Predict price
    prediction = model.predict(input_data)

    price = prediction[0] * 100000

    st.success(f"Predicted House Price: ${price:,.2f}")
