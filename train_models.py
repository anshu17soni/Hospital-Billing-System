"""
Hospital Billing Management System - ML Model Training
Models: Linear Regression, KNN, Gradient Boosting (XGBoost-equivalent)
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv('hospital_billing.csv')

X = df.drop('insurance_charges', axis=1)
y = df['insurance_charges']

# ── Feature groups ─────────────────────────────────────────────────────────────
numeric_features = ['age', 'bmi', 'children', 'length_of_stay']
binary_features   = ['smoker', 'diabetes', 'hypertension']
cat_features      = ['gender', 'region', 'admission_type']

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numeric_features),
    ('bin', 'passthrough', binary_features),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_features),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Define models ──────────────────────────────────────────────────────────────
models = {
    'Linear Regression': LinearRegression(),
    'KNN': KNeighborsRegressor(n_neighbors=7),
    'Gradient Boosting (XGBoost-equivalent)': GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42
    ),
}

results = {}
trained_pipelines = {}

# ── Train & evaluate ───────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("HOSPITAL BILLING SYSTEM — MODEL COMPARISON")
print(f"{'='*60}")
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}\n")

for name, model in models.items():
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
    trained_pipelines[name] = pipe

    print(f"Model : {name}")
    print(f"  MAE  = ₹{mae:>10,.2f}")
    print(f"  RMSE = ₹{rmse:>10,.2f}")
    print(f"  R²   = {r2:.4f}")
    print()

# ── Pick best model ────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['R2'])
print(f"{'='*60}")
print(f"Best Model: {best_name}  (R² = {results[best_name]['R2']:.4f})")
print(f"{'='*60}\n")

# ── Save artifacts ─────────────────────────────────────────────────────────────
with open('models.pkl', 'wb') as f:
    pickle.dump(trained_pipelines, f)

with open('results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("Saved: models.pkl, results.pkl")
