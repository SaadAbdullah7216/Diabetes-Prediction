# 🩺 DiabetesCare AI

> AI-powered diabetes risk prediction with explainable machine learning — a portfolio-grade project.

---

## 🎯 Overview

DiabetesCare AI predicts the risk of diabetes using the **Pima Indians Diabetes Dataset** (768 patients, 8 clinical features). It combines a multi-model ML pipeline with an interactive Streamlit dashboard featuring real-time predictions, SHAP explainability, and PDF report generation.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Patient Input Form** | Sidebar sliders for all 8 clinical parameters |
| **BMI Calculator** | Built-in weight/height → BMI calculator |
| **Risk Gauge** | Animated Plotly gauge showing Low / Medium / High risk |
| **SHAP Explanations** | Feature contribution chart explaining *why* the model predicts |
| **What-If Analysis** | Change one parameter and see risk change in real-time |
| **Model Comparison** | Side-by-side metrics for Logistic Regression, Random Forest, XGBoost |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Data & ML | Pandas, Scikit-learn, XGBoost |
| Explainability | SHAP |
| Visualization | Plotly, Matplotlib, Seaborn |
| Web App | Streamlit |
| PDF Generation | fpdf2 |
| Deployment | Streamlit Cloud |

---

## 📁 Project Structure

```
Disease Prediction/
├── data/
│   └── diabetes.csv          # Pima Indians dataset
├── notebooks/
│   ├── train_model.py        # EDA + model training pipeline
│   └── plots/                # Generated EDA & comparison plots
├── model/
│   ├── best_model.pkl        # Trained XGBoost model
│   ├── scaler.pkl            # StandardScaler
│   ├── shap_explainer.pkl    # SHAP TreeExplainer
│   ├── feature_names.pkl     # Feature column names
│   └── metadata.pkl          # Model comparison metrics
├── app/
│   └── app.py                # Streamlit application
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/yourusername/DiabetesCare-AI.git
cd DiabetesCare-AI
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python notebooks/train_model.py
```
This generates EDA plots in `notebooks/plots/` and saves model artifacts to `model/`.

### 3. Run the App
```bash
streamlit run app/app.py
```
Open `http://localhost:8501` in your browser.

---

## 📊 Model Performance

| Model | Accuracy | F1 Score | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 0.7078 | 0.5455 | 0.8130 |
| Random Forest | 0.7338 | 0.5773 | 0.8115 |
| **XGBoost** ✅ | **0.7532** | **0.6346** | **0.8270** |

---

## 🔬 Key Insights

1. **Glucose** is the #1 predictor of diabetes risk (SHAP importance: 1.39)
2. **BMI** is the #2 factor (SHAP: 0.83) — high BMI + high glucose = highest risk
3. **Age** and **Diabetes Pedigree Function** are significant secondary factors
4. Dataset has class imbalance: 500 non-diabetic vs 268 diabetic
5. Zero-value anomalies detected and imputed: Insulin (48.7%), SkinThickness (29.6%)

---

## ⚠️ Disclaimer

This is an **educational project** for portfolio purposes. It should **not** be used for actual medical diagnosis. Always consult a qualified healthcare professional.

---

## 📝 License

MIT License — Feel free to use, modify, and share.
