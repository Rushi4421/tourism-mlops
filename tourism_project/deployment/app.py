from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Wellness Tourism Purchase Predictor",
    page_icon="🌴",
    layout="centered",
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tourism.csv"
MODEL_PATH = ROOT / "model_building" / "best_tourism_model_v1.joblib"

FEATURES = [
    "Age", "TypeofContact", "CityTier", "Occupation", "Gender",
    "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting",
    "Designation", "MonthlyIncome",
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_reference_data():
    return pd.read_csv(DATA_PATH)

st.title("🌴 Wellness Tourism Package Predictor")
st.write(
    "Estimate the likelihood that a customer will purchase a wellness "
    "tourism package using information available before the sales pitch."
)

try:
    model = load_model()
    reference = load_reference_data()
except Exception as exc:
    st.error(f"Could not load the model or reference data: {exc}")
    st.stop()

def choices(column):
    values = reference[column].dropna().unique().tolist()
    return sorted(values, key=lambda x: str(x))

def numeric_choices(column):
    values = sorted(reference[column].dropna().unique().tolist())
    return values

with st.form("customer_details"):
    st.subheader("Customer information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=int(reference["Age"].min()),
            max_value=int(reference["Age"].max()),
            value=int(reference["Age"].median()),
        )
        contact = st.selectbox("Type of contact", choices("TypeofContact"))
        city_tier = st.selectbox("City tier", numeric_choices("CityTier"))
        occupation = st.selectbox("Occupation", choices("Occupation"))
        gender = st.selectbox("Gender", choices("Gender"))
        visitors = st.selectbox(
            "Number of persons visiting",
            numeric_choices("NumberOfPersonVisiting"),
        )
        property_star = st.selectbox(
            "Preferred property rating (stars)",
            numeric_choices("PreferredPropertyStar"),
        )

    with col2:
        marital_status = st.selectbox(
            "Marital status", choices("MaritalStatus")
        )
        trips = st.selectbox(
            "Number of trips per year", numeric_choices("NumberOfTrips")
        )
        passport = st.selectbox(
            "Has a passport?", numeric_choices("Passport")
        )
        own_car = st.selectbox(
            "Owns a car?", numeric_choices("OwnCar")
        )
        children = st.selectbox(
            "Number of children visiting",
            numeric_choices("NumberOfChildrenVisiting"),
        )
        designation = st.selectbox(
            "Designation", choices("Designation")
        )
        monthly_income = st.number_input(
            "Monthly income",
            min_value=float(reference["MonthlyIncome"].min()),
            max_value=float(reference["MonthlyIncome"].max()),
            value=float(reference["MonthlyIncome"].median()),
            step=1000.0,
        )

    submitted = st.form_submit_button(
        "Predict purchase likelihood",
        use_container_width=True,
    )

if submitted:
    customer = pd.DataFrame([{
        "Age": age,
        "TypeofContact": contact,
        "CityTier": city_tier,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": visitors,
        "PreferredPropertyStar": property_star,
        "MaritalStatus": marital_status,
        "NumberOfTrips": trips,
        "Passport": passport,
        "OwnCar": own_car,
        "NumberOfChildrenVisiting": children,
        "Designation": designation,
        "MonthlyIncome": monthly_income,
    }], columns=FEATURES)

    try:
        prediction = int(model.predict(customer)[0])
        probability = float(model.predict_proba(customer)[0][1])

        st.divider()
        st.subheader("Prediction result")
        st.metric("Estimated purchase probability", f"{probability:.1%}")

        if prediction == 1:
            st.success("The model predicts that this customer is likely to purchase.")
        else:
            st.info("The model predicts that this customer is unlikely to purchase.")

        st.caption(
            "Prediction uses a 0.50 classification threshold. "
            "This is a model estimate, not a guarantee of customer behaviour."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("About this model"):
    st.write(
        "The selected model is a Random Forest pipeline. It was selected "
        "using the highest mean cross-validation F1 score among six "
        "candidate algorithms."
    )
    st.write("The model uses 14 pre-contact customer features.")
    st.write(
        "Pitch-stage fields such as pitch duration, follow-ups, "
        "product pitched and pitch satisfaction are excluded to avoid "
        "using information unavailable at the intended prediction time."
    )
