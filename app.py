import streamlit as st
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination

# Page title
st.set_page_config(page_title="Heart Disease Risk Assessment", layout="centered")
st.title("🫀 Heart Disease Risk Assessment")
st.write("Clinical Decision Support Tool (Prototype)")

# Load and train model (once)
@st.cache_resource
def load_model():
    data = pd.read_csv("data/heart_disease_cleaned.csv")

    model = DiscreteBayesianNetwork([
        ('age_group', 'bp_level'),
        ('age_group', 'chol_level'),
        ('bp_level', 'target'),
        ('chol_level', 'target'),
        ('sex', 'target'),
        ('fbs', 'target'),
        ('exang', 'target'),
        ('thal', 'target'),
        ('ca', 'target')
    ])

    model.fit(
        data,
        estimator=BayesianEstimator,
        prior_type="BDeu",
        equivalent_sample_size=10
    )

    return VariableElimination(model)

inference = load_model()


# Doctor input form
st.header("Enter Patient Details")

patient_name = st.text_input("Patient Name")

age_group = st.selectbox(
    "Age Group",
    ["Young", "Middle", "Senior", "Elder"]
)

bp_level = st.selectbox(
    "Blood Pressure Level",
    ["Normal", "Elevated", "High"]
)

chol_level = st.selectbox(
    "Cholesterol Level",
    ["Normal", "Borderline", "High"]
)

sex = st.selectbox("Sex", ["Female", "Male"])
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
thal = st.selectbox("Thalassemia", ["0", "1", "2", "3"])
ca = st.selectbox("Number of Major Vessels (CA)", ["0", "1", "2", "3", "4"])

# Convert inputs to numeric
mapping = {
    "Young": 0, "Middle": 1, "Senior": 2, "Elder": 3,
    "Normal": 0, "Borderline": 1, "High": 2,
    "Female": 0, "Male": 1,
    "No": 0, "Yes": 1
}

# Predict button
if st.button("Predict Risk"):
    evidence = {
        'age_group': mapping[age_group],
        'bp_level': mapping[bp_level],
        'chol_level': mapping[chol_level],
        'sex': mapping[sex],
        'fbs': mapping[fbs],
        'exang': mapping[exang],
        'thal': int(thal),
        'ca': int(ca)
    }

    result = inference.query(variables=['target'], evidence=evidence)
    risk = result.values[1] * 100

    st.subheader(f"Patient: {patient_name}")
    st.success(f"Estimated Heart Disease Risk: **{risk:.2f}%**")

    st.info(
        "⚠️ This tool provides probabilistic risk estimates and is intended "
        "to support clinical decision-making, not replace medical diagnosis."
    )
