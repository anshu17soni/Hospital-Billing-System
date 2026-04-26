# 🏥 Hospital Billing Management System using ML

The Hospital Billing Management System is a comprehensive Machine Learning web application built with Streamlit. It leverages synthetic healthcare data to predict hospital billing charges for patients based on various clinical and demographic factors. This project demonstrates the end-to-end ML lifecycle: from data generation and preprocessing to model training, evaluation, and interactive deployment.

The application predicts insurance charges using three trained ML models:
- **Linear Regression**
- **K-Nearest Neighbors (KNN)**
- **Gradient Boosting (XGBoost-equivalent)**

---

## 📁 Project Structure

```
hospital-billing-ml/
├── generate_data.py      # Generates synthetic hospital billing dataset
├── train_models.py       # Trains all 3 models, prints comparison, saves .pkl files
├── app.py                # Streamlit web app
├── requirements.txt      # Python dependencies
├── hospital_billing.csv  # Generated after running generate_data.py
├── models.pkl            # Saved trained pipelines
└── results.pkl           # Saved evaluation metrics
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python generate_data.py
```

### 3. Train models
```bash
python train_models.py
```
This will print a comparison table like:
```
Model : Linear Regression     R² = 0.9387   MAE = ₹1,685
Model : KNN                   R² = 0.6299   MAE = ₹3,729
Model : Gradient Boosting      R² = 0.9254   MAE = ₹1,898
```

### 4. Run the web app
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 🔮 Features

### Predict Page
- Enter patient details (age, BMI, smoker, region, etc.)
- Instantly predicts insurance charges
- Shows risk level (Low / Moderate / High)
- Highlights key cost drivers

### Model Comparison Page
- Side-by-side R², MAE, RMSE comparison
- Visual bar charts
- Interpretation notes

### Data Explorer Page
- Filter records by age, smoker status, admission type
- Summary statistics
- Charges breakdown by region and admission type

---

## 🧪 Dataset Features

| Feature          | Type        | Description                           |
|------------------|-------------|---------------------------------------|
| age              | Numeric     | Patient age (18–84)                   |
| gender           | Categorical | male / female                         |
| bmi              | Numeric     | Body Mass Index                       |
| children         | Numeric     | Number of dependents                  |
| smoker           | Binary      | 1 = smoker, 0 = non-smoker            |
| region           | Categorical | northeast/northwest/southeast/southwest|
| diabetes         | Binary      | 1 = diabetic                          |
| hypertension     | Binary      | 1 = hypertensive                      |
| admission_type   | Categorical | emergency / urgent / elective         |
| length_of_stay   | Numeric     | Days in hospital                      |
| insurance_charges| Target (₹)  | Predicted billing amount              |

---

## 📊 Results

| Model               | R² Score | MAE (₹) |
|---------------------|----------|---------|
| Linear Regression   | 0.9387   | 1,685   |
| KNN                 | 0.6299   | 3,729   |
| Gradient Boosting   | 0.9254   | 1,898   |

**Linear Regression wins** — because billing charges have strong linear relationships with age, BMI, and smoker status.

---

*Built by Anshuman Kumar Soni — B.Tech CSE, JAIN University*
