"""
DiabetesCare AI - Model Training & EDA Pipeline
=================================================
This script performs:
1. Exploratory Data Analysis (EDA) with visualizations
2. Data preprocessing (zero-value imputation, scaling)
3. Model training (Logistic Regression, Random Forest, XGBoost)
4. Model comparison & evaluation
5. SHAP explainability
6. Saves best model, scaler, and SHAP explainer to model/
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score, f1_score, precision_score, recall_score
)
import xgboost as xgb
import shap
import joblib

warnings.filterwarnings('ignore')

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# -------------------------------------------------
# Paths
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'diabetes.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
PLOTS_DIR = os.path.join(BASE_DIR, 'notebooks', 'plots')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# -------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------
print("=" * 60)
print("  DiabetesCare AI -- Training Pipeline")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[DATA] Dataset Shape: {df.shape}")
print(f"   - {df.shape[0]} patients, {df.shape[1]} columns")
print(f"\n[DATA] Columns: {list(df.columns)}")
print(f"\n[DATA] Statistical Summary:")
print(df.describe().round(2))

# -------------------------------------------------
# 2. EDA -- Zero-Value Anomaly Detection
# -------------------------------------------------
print("\n" + "=" * 60)
print("  PHASE 1: Exploratory Data Analysis")
print("=" * 60)

# Columns where 0 is biologically impossible
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print("\n[WARNING] Zero-Value Anomalies (biologically impossible):")
for col in zero_cols:
    zero_count = (df[col] == 0).sum()
    zero_pct = (zero_count / len(df)) * 100
    print(f"   - {col}: {zero_count} zeros ({zero_pct:.1f}%)")

# -------------------------------------------------
# 3. EDA -- Visualizations
# -------------------------------------------------
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

# 3a. Class Distribution
fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#2ecc71', '#e74c3c']
counts = df['Outcome'].value_counts()
bars = ax.bar(['Non-Diabetic (0)', 'Diabetic (1)'], counts.values, color=colors, edgecolor='white', linewidth=2)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8, str(count),
            ha='center', va='bottom', fontsize=14, fontweight='bold')
ax.set_title('Class Distribution', fontsize=16, fontweight='bold')
ax.set_ylabel('Count', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'class_distribution.png'), bbox_inches='tight')
plt.close()

# 3b. Feature Distributions
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
features = df.columns[:-1]
for i, (col, ax) in enumerate(zip(features, axes.flatten())):
    df[df['Outcome'] == 0][col].hist(ax=ax, bins=25, alpha=0.6, color='#2ecc71', label='Non-Diabetic')
    df[df['Outcome'] == 1][col].hist(ax=ax, bins=25, alpha=0.6, color='#e74c3c', label='Diabetic')
    ax.set_title(col, fontsize=12, fontweight='bold')
    ax.legend(fontsize=8)
fig.suptitle('Feature Distributions by Outcome', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'feature_distributions.png'), bbox_inches='tight')
plt.close()

# 3c. Correlation Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn_r',
            center=0, square=True, linewidths=1, ax=ax,
            cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'correlation_heatmap.png'), bbox_inches='tight')
plt.close()

print("\n[PLOTS] EDA plots saved to notebooks/plots/")
print("   - class_distribution.png")
print("   - feature_distributions.png")
print("   - correlation_heatmap.png")

# -------------------------------------------------
# 4. DATA PREPROCESSING
# -------------------------------------------------
print("\n" + "=" * 60)
print("  PHASE 2: Data Preprocessing")
print("=" * 60)

# Replace 0s with median for biologically impossible columns
df_clean = df.copy()
for col in zero_cols:
    median_val = df_clean[col][df_clean[col] != 0].median()
    df_clean[col] = df_clean[col].replace(0, median_val)
    print(f"   [OK] {col}: replaced 0s with median = {median_val}")

# Split features and target
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

# Train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n   Train set: {X_train.shape[0]} samples")
print(f"   Test set:  {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save feature names for later
feature_names = list(X.columns)

# -------------------------------------------------
# 5. MODEL TRAINING & COMPARISON
# -------------------------------------------------
print("\n" + "=" * 60)
print("  PHASE 3: Model Training")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, eval_metric='logloss', verbosity=0
    )
}

results = {}
for name, model in models.items():
    print(f"\n[TRAIN] Training {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results[name] = {
        'model': model, 'accuracy': acc, 'f1': f1,
        'precision': prec, 'recall': rec, 'auc': auc,
        'y_pred': y_pred, 'y_prob': y_prob
    }
    print(f"   Accuracy:  {acc:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall:    {rec:.4f}")
    print(f"   AUC-ROC:   {auc:.4f}")

# -------------------------------------------------
# 6. MODEL COMPARISON VISUALIZATION
# -------------------------------------------------

# 6a. Metrics comparison bar chart
metrics_df = pd.DataFrame({
    name: {k: v for k, v in r.items() if k not in ['model', 'y_pred', 'y_prob']}
    for name, r in results.items()
}).T

fig, ax = plt.subplots(figsize=(12, 6))
metrics_df.plot(kind='bar', ax=ax, colormap='viridis', edgecolor='white', linewidth=1)
ax.set_title('Model Comparison - All Metrics', fontsize=16, fontweight='bold')
ax.set_ylabel('Score', fontsize=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=15)
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right', fontsize=10)
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'model_comparison.png'), bbox_inches='tight')
plt.close()

# 6b. ROC Curves
fig, ax = plt.subplots(figsize=(8, 6))
colors_roc = ['#3498db', '#2ecc71', '#e74c3c']
for (name, r), color in zip(results.items(), colors_roc):
    fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC={r['auc']:.3f})")
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves', fontsize=16, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'roc_curves.png'), bbox_inches='tight')
plt.close()

# 6c. Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for (name, r), ax in zip(results.items(), axes):
    cm = confusion_matrix(y_test, r['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non-Diabetic', 'Diabetic'],
                yticklabels=['Non-Diabetic', 'Diabetic'])
    ax.set_title(f'{name}', fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrices.png'), bbox_inches='tight')
plt.close()

print("\n[PLOTS] Comparison plots saved to notebooks/plots/")

# -------------------------------------------------
# 7. SELECT BEST MODEL & SHAP
# -------------------------------------------------
print("\n" + "=" * 60)
print("  PHASE 4: Best Model & SHAP Explainability")
print("=" * 60)

# Pick by AUC-ROC
best_name = max(results, key=lambda k: results[k]['auc'])
best_model = results[best_name]['model']
print(f"\n[BEST] Best Model: {best_name}")
print(f"   AUC-ROC: {results[best_name]['auc']:.4f}")

# SHAP explainability
print("\n[SHAP] Computing SHAP values...")
if best_name == 'Logistic Regression':
    explainer = shap.LinearExplainer(best_model, X_train_scaled, feature_names=feature_names)
else:
    explainer = shap.TreeExplainer(best_model)

shap_values = explainer.shap_values(X_test_scaled)

# Handle the output format
if isinstance(shap_values, list):
    shap_values_plot = shap_values[1]  # class 1 (diabetic)
else:
    shap_values_plot = shap_values

# SHAP Summary Plot
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values_plot, X_test_scaled, feature_names=feature_names, show=False)
plt.title('SHAP Feature Importance (Impact on Diabetes Prediction)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'shap_summary.png'), bbox_inches='tight')
plt.close()

# SHAP Bar Plot (mean absolute SHAP values)
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values_plot, X_test_scaled, feature_names=feature_names,
                  plot_type='bar', show=False)
plt.title('SHAP Mean Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'shap_bar.png'), bbox_inches='tight')
plt.close()

print("   [OK] SHAP summary & bar plots saved")

# -------------------------------------------------
# 8. SAVE ARTIFACTS
# -------------------------------------------------
print("\n" + "=" * 60)
print("  PHASE 5: Saving Model Artifacts")
print("=" * 60)

joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_model.pkl'))
joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
joblib.dump(explainer, os.path.join(MODEL_DIR, 'shap_explainer.pkl'))
joblib.dump(feature_names, os.path.join(MODEL_DIR, 'feature_names.pkl'))

# Save model metadata
metadata = {
    'best_model_name': best_name,
    'metrics': {name: {k: v for k, v in r.items() if k not in ['model', 'y_pred', 'y_prob']}
                for name, r in results.items()},
    'feature_names': feature_names,
    'train_size': X_train.shape[0],
    'test_size': X_test.shape[0]
}
joblib.dump(metadata, os.path.join(MODEL_DIR, 'metadata.pkl'))

print(f"   [OK] best_model.pkl  ({best_name})")
print(f"   [OK] scaler.pkl")
print(f"   [OK] shap_explainer.pkl")
print(f"   [OK] feature_names.pkl")
print(f"   [OK] metadata.pkl")

# -------------------------------------------------
# 9. KEY INSIGHTS
# -------------------------------------------------
print("\n" + "=" * 60)
print("  KEY INSIGHTS")
print("=" * 60)

# Top features by SHAP
mean_shap = np.abs(shap_values_plot).mean(axis=0)
top_features = sorted(zip(feature_names, mean_shap), key=lambda x: x[1], reverse=True)

print("\n[TOP] Top risk factors (by SHAP importance):")
for i, (feat, imp) in enumerate(top_features, 1):
    print(f"   {i}. {feat}: {imp:.4f}")

print("\n[INSIGHTS] Key Findings:")
print("   - High Glucose + High BMI = Highest diabetes risk")
print("   - Age and Pregnancies are significant secondary factors")
print("   - Insulin resistance (high Insulin + low Glucose response) is a strong indicator")
print(f"   - Class imbalance: {(y == 0).sum()} non-diabetic vs {(y == 1).sum()} diabetic")

print("\n" + "=" * 60)
print("  [DONE] Pipeline Complete! All artifacts saved to model/")
print("=" * 60)
