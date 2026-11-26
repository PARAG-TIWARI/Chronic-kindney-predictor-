from pathlib import Path
import pickle

import pandas as pd
import streamlit as st


@st.cache_resource
def load_artifacts():
    """Load the fitted scaler and classifier once per Streamlit process."""
    model_dir = Path(__file__).resolve().parent / "model"

    with (model_dir / "scaler.pkl").open("rb") as scaler_file:
        scaler = pickle.load(scaler_file)

    with (model_dir / "model_gbc.pkl").open("rb") as model_file:
        model = pickle.load(model_file)

    return scaler, model


try:
    scaler, model_gbc = load_artifacts()
except FileNotFoundError as exc:
    st.error(
        "A required model artifact is missing. Ensure that "
        "`model/scaler.pkl` and `model/model_gbc.pkl` exist in the repository."
    )
    st.stop()


def predict_chronic_disease(age, bp, sg, al, hemo, sc, htn, dm, cad, appet, pc):
    """Generate a class prediction for one set of selected input features."""
    input_data = {
        "age": [age],
        "bp": [bp],
        "sg": [sg],
        "al": [al],
        "hemo": [hemo],
        "sc": [sc],
        "htn": [htn],
        "dm": [dm],
        "cad": [cad],
        "appet": [appet],
        "pc": [pc],
    }
    features = pd.DataFrame(input_data)

    categorical_mappings = {
        "htn": {"yes": 1, "no": 0},
        "dm": {"yes": 1, "no": 0},
        "cad": {"yes": 1, "no": 0},
        "appet": {"good": 1, "poor": 0},
        "pc": {"normal": 1, "abnormal": 0},
    }
    for column, mapping in categorical_mappings.items():
        features[column] = features[column].map(mapping)

    numeric_columns = ["age", "bp", "sg", "al", "hemo", "sc"]
    features[numeric_columns] = scaler.transform(features[numeric_columns])

    prediction = model_gbc.predict(features)
    return prediction[0]


st.set_page_config(
    page_title="Chronic Kidney Disease Prediction",
    page_icon="🩺",
    layout="centered",
)

st.title("Chronic Kidney Disease Prediction")
st.caption(
    "Educational machine-learning demonstration — not a medical diagnostic tool."
)
st.warning(
    "Do not use this output for medical decisions. Consult a qualified "
    "healthcare professional for medical advice, diagnosis, or treatment."
)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=48)
    bp = st.number_input("Blood Pressure", min_value=40, max_value=200, value=80)
    sg = st.number_input(
        "Specific Gravity", min_value=1.005, max_value=1.050, value=1.020
    )
    al = st.number_input("Albumin", min_value=0.0, max_value=5.0, value=1.0)
    hemo = st.number_input("Hemoglobin", min_value=5.0, max_value=20.0, value=15.4)
    sc = st.number_input("Serum Creatinine", min_value=0.5, max_value=10.0, value=1.2)

with col2:
    htn = st.selectbox("Hypertension", ["yes", "no"])
    dm = st.selectbox("Diabetes", ["yes", "no"])
    cad = st.selectbox("Coronary Artery Disease", ["yes", "no"])
    appet = st.selectbox("Appetite", ["good", "poor"])
    pc = st.selectbox("Pus Cell Status", ["normal", "abnormal"])

if st.button("Run prediction", type="primary"):
    result = predict_chronic_disease(
        age, bp, sg, al, hemo, sc, htn, dm, cad, appet, pc
    )

    if result == 1:
        st.error("Model output: CKD class predicted.")
    else:
        st.success("Model output: not-CKD class predicted.")

    st.caption(
        "This is an experimental model output, not a diagnosis or an estimate "
        "of an individual's clinical risk."
    )
