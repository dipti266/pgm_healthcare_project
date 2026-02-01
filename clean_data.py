import pandas as pd

# Load raw data
df = pd.read_csv("data/heart_disease.csv")
clean_df = df.copy()

# ---------- Explicit discretization ----------
def age_to_group(age):
    if age < 40:
        return 0   # Young
    elif age < 55:
        return 1   # Middle
    elif age < 70:
        return 2   # Senior
    else:
        return 3   # Elder

def bp_to_level(bp):
    if bp < 120:
        return 0   # Normal
    elif bp < 140:
        return 1   # Elevated
    else:
        return 2   # High

def chol_to_level(chol):
    if chol <= 200:
        return 0   # Normal
    elif 200 < chol <= 240:
        return 1   # Borderline
    else:
        return 2   # High

# Apply transformations
clean_df['age_group'] = clean_df['age'].apply(age_to_group)
clean_df['bp_level'] = clean_df['trestbps'].apply(bp_to_level)
clean_df['chol_level'] = clean_df['chol'].apply(chol_to_level)

# Select features for Bayesian Network
bn_df = clean_df[
    [
        'age_group',
        'sex',
        'bp_level',
        'chol_level',
        'fbs',
        'exang',
        'thal',
        'ca',
        'target'
    ]
]

# Ensure all are int (pgmpy loves this)
bn_df = bn_df.astype(int)

# Save cleaned data
bn_df.to_csv("data/heart_disease_cleaned.csv", index=False)
print("Cleaned dataset saved successfully")
