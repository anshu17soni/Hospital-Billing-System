import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

ages = np.random.randint(18, 85, n)
bmi = np.round(np.random.normal(28, 6, n).clip(15, 55), 1)
children = np.random.randint(0, 5, n)
smoker = np.random.choice([0, 1], n, p=[0.78, 0.22])
region = np.random.choice(['northeast', 'northwest', 'southeast', 'southwest'], n)
gender = np.random.choice(['male', 'female'], n)
diabetes = np.random.choice([0, 1], n, p=[0.85, 0.15])
hypertension = np.random.choice([0, 1], n, p=[0.80, 0.20])
admission_type = np.random.choice(['emergency', 'elective', 'urgent'], n, p=[0.3, 0.5, 0.2])
los = np.random.randint(1, 20, n)  # length of stay in days

# Compute insurance charges with realistic interactions
charges = (
    3000
    + ages * 150
    + (bmi - 25).clip(0) * 400
    + children * 500
    + smoker * 15000
    + diabetes * 3000
    + hypertension * 2000
    + los * 800
    + np.where(admission_type == 'emergency', 5000, 0)
    + np.where(admission_type == 'urgent', 2000, 0)
    + np.random.normal(0, 2000, n)
).clip(1500)

charges = np.round(charges, 2)

df = pd.DataFrame({
    'age': ages,
    'gender': gender,
    'bmi': bmi,
    'children': children,
    'smoker': smoker,
    'region': region,
    'diabetes': diabetes,
    'hypertension': hypertension,
    'admission_type': admission_type,
    'length_of_stay': los,
    'insurance_charges': charges
})

df.to_csv('hospital_billing.csv', index=False)
print(f"Dataset created: {df.shape}")
print(df.head())
print(df.describe())
