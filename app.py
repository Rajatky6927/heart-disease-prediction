
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Risk Prediction")
st.write("Enter patient medical information to predict heart disease.")

MODEL_PATH = Path("outputs/models/gaussian_nb_final_bundle_binary.pkl")
DATA_PATH = Path("data/heart_disease_uci.csv")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, na_values="?")

try:
    bundle = load_model()
    data = load_data()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

model = bundle["model"]
preprocessor = bundle["preprocessor"]
feature_names = bundle["feature_names"]
numeric_features = bundle["numeric_features"]
categorical_features = bundle["categorical_features"]

st.subheader("Patient Information")

user_data = {}

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    for i, feature in enumerate(numeric_features):
        with (col1 if i % 2 == 0 else col2):
            values = pd.to_numeric(data[feature], errors="coerce")
            default = float(values.median())
            minimum = float(values.min())
            maximum = float(values.max())

            user_data[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=minimum,
                max_value=maximum,
                value=default
            )

    for i, feature in enumerate(categorical_features):
        with (col1 if i % 2 == 0 else col2):
            options = sorted(
                data[feature].dropna().unique().tolist(),
                key=str
            )

            if options:
                user_data[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options
                )

    submitted = st.form_submit_button(
        "Predict Heart Disease Risk",
        use_container_width=True
    )

if submitted:
    input_df = pd.DataFrame([user_data])

    try:
        transformed = preprocessor.transform(input_df)

        transformed_df = pd.DataFrame(
            transformed,
            columns=feature_names
        )

        prediction = int(model.predict(transformed_df)[0])

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Heart Disease Detected by the Model")
        else:
            st.success("No Heart Disease Predicted by the Model")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(transformed_df)[0]
            positive_index = list(model.classes_).index(1)
            risk = float(probabilities[positive_index]) * 100

            st.metric(
                "Model-estimated probability of heart disease",
                f"{risk:.2f}%"
            )

        st.caption(
            "Educational demonstration only. "
            "This prediction is not a medical diagnosis."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
