import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination

# Load cleaned dataset
data = pd.read_csv("data/heart_disease_cleaned.csv")

# Build Bayesian Network structure (MODEL)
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

# Train the model USING Bayesian Estimation (SMOOTHING)
model.fit(
    data,
    estimator=BayesianEstimator,
    prior_type="BDeu",
    equivalent_sample_size=10
)

print(" Bayesian Network trained with Bayesian Estimator")

# Inference
inference = VariableElimination(model)

# Example patient
result = inference.query(
    variables=['target'],
    evidence={
        'age_group': 1,
        'bp_level': 2,
        'chol_level': 2,
        'sex': 0,
        'fbs': 0,
        'exang': 0,
        'thal': 2,
        'ca': 1
    }
)

risk = result.values[1] * 100
print(f"\nEstimated heart disease risk: {risk:.2f}%")

print("\n🔍 Inference Result:")
print(result)
def predict_patient_risk(inference):
    name = input("Enter patient name: ")

    evidence = {
        'age_group': int(input("Age group (0-Young,1-Middle,2-Senior,3-Elder): ")),
        'bp_level': int(input("BP level (0-Normal,1-Elevated,2-High): ")),
        'chol_level': int(input("Chol level (0-Normal,1-Borderline,2-High): ")),
        'sex': int(input("Sex (0-Female,1-Male): ")),
        'fbs': int(input("Fasting blood sugar (0/1): ")),
        'exang': int(input("Exercise angina (0/1): ")),
        'thal': int(input("Thal (0–3): ")),
        'ca': int(input("CA (0–4): "))
    }

    result = inference.query(variables=['target'], evidence=evidence)
    prob = result.values[1] * 100

    print(f"\nPatient: {name}")
    print(f"Estimated heart disease risk: {prob:.2f}%")

predict_patient_risk(inference)
