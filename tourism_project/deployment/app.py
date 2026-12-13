import os

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Wellness Package Predictor", layout="centered")

# the hosting script sets MODEL_REPO as a variable on the Space
MODEL_REPO = os.getenv("MODEL_REPO", "")
MODEL_FILE = "best_tourism_model_v1.joblib"

# column order has to match what the model was trained on
FEATURES = ["Age", "TypeofContact", "CityTier", "DurationOfPitch", "Occupation", "Gender",
            "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
            "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport",
            "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting",
            "Designation", "MonthlyIncome"]


@st.cache_resource
def load_model():
    path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, repo_type="model")
    return joblib.load(path)


st.title("Wellness Tourism Package Predictor")
st.write(
    "Fill in the customer details below and the model will estimate how likely this "
    "customer is to buy the Wellness Tourism Package. This helps the sales team decide "
    "who is worth calling first."
)

if not MODEL_REPO:
    st.error("MODEL_REPO is not set for this Space, so the model can't be loaded.")
    st.stop()

st.subheader("Customer details")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", min_value=18, max_value=80, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital status", ["Single", "Married", "Divorced", "Unmarried"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
with c2:
    income = st.number_input("Monthly income", min_value=1000, max_value=150000, value=22000, step=500)
    city_tier = st.selectbox("City tier", [1, 2, 3])
    passport = st.selectbox("Holds a valid passport?", ["No", "Yes"])
    own_car = st.selectbox("Owns a car?", ["No", "Yes"])
    contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])

st.subheader("Trip preferences")
c3, c4 = st.columns(2)
with c3:
    persons = st.number_input("People visiting", min_value=1, max_value=10, value=3)
    children = st.number_input("Children under 5 visiting", min_value=0, max_value=5, value=1)
with c4:
    star = st.selectbox("Preferred property star", [3, 4, 5])
    trips = st.number_input("Trips per year", min_value=1, max_value=30, value=3)

st.subheader("Sales pitch")
c5, c6 = st.columns(2)
with c5:
    product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    followups = st.number_input("Number of follow-ups", min_value=0, max_value=10, value=4)
with c6:
    duration = st.number_input("Pitch duration (minutes)", min_value=1, max_value=150, value=15)
    satisfaction = st.selectbox("Pitch satisfaction score", [1, 2, 3, 4, 5], index=2)

threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                      help="Lower it if you would rather call more people and miss fewer buyers.")

if st.button("Predict"):
    row = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": city_tier,
        "DurationOfPitch": duration, "Occupation": occupation, "Gender": gender,
        "NumberOfPersonVisiting": persons, "NumberOfFollowups": followups,
        "ProductPitched": product, "PreferredPropertyStar": star,
        "MaritalStatus": marital, "NumberOfTrips": trips,
        "Passport": 1 if passport == "Yes" else 0,
        "PitchSatisfactionScore": satisfaction,
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": children, "Designation": designation,
        "MonthlyIncome": income,
    }])[FEATURES]

    model = load_model()
    prob = float(model.predict_proba(row)[0, 1])

    st.subheader("Result")
    st.progress(min(max(prob, 0.0), 1.0))
    st.write(f"Estimated probability of purchase: **{prob:.1%}**")
    if prob >= threshold:
        st.success("Likely to buy the package. Worth prioritising for a call.")
    else:
        st.warning("Unlikely to buy the package at the current threshold.")
