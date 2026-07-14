"""
Customer Churn Prediction
=========================
Predicts which telecom customers are likely to churn using
machine learning. Covers EDA, feature engineering, model
training, evaluation, and business interpretation.

Author : Sowmya Sree Vempalli Suresh
Dataset: Telco Customer Churn (7,043 customers, 18 features)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

SEED = 42
PALETTE = {"Yes": "#E24B4A", "No": "#1D9E75"}

# ─────────────────────────────────────────────
# 1. LOAD & INSPECT
# ─────────────────────────────────────────────

df = pd.read_csv("data/telco_churn.csv")
print("=" * 55)
print("CUSTOMER CHURN PREDICTION — SOWMYA SREE VEMPALLI SURESH")
print("=" * 55)
print(f"\nDataset shape : {df.shape}")
print(f"Churn rate    : {(df['Churn'] == 'Yes').mean():.1%}")
print(f"Missing values: {df.isnull().sum().sum()}")
print("\nColumn types:\n", df.dtypes.value_counts())

# ─────────────────────────────────────────────
# 2. EDA VISUALISATION
# ─────────────────────────────────────────────

fig = plt.figure(figsize=(16, 12))
fig.suptitle("Exploratory Data Analysis — Telco Customer Churn",
             fontsize=15, fontweight="bold", y=1.01)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# 2a. Churn distribution
ax0 = fig.add_subplot(gs[0, 0])
counts = df["Churn"].value_counts()
bars = ax0.bar(counts.index, counts.values,
               color=[PALETTE[k] for k in counts.index], width=0.5, edgecolor="white")
ax0.set_title("Churn Distribution", fontweight="bold")
ax0.set_ylabel("Customers")
for bar, val in zip(bars, counts.values):
    ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
             f"{val:,}\n({val/len(df):.0%})", ha="center", va="bottom", fontsize=10)
ax0.set_ylim(0, counts.max() * 1.2)

# 2b. Churn by contract type
ax1 = fig.add_subplot(gs[0, 1])
ct = df.groupby(["Contract", "Churn"]).size().unstack(fill_value=0)
ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
ct_pct["Yes"].sort_values().plot(kind="barh", ax=ax1,
                                  color="#E24B4A", edgecolor="white")
ax1.set_title("Churn Rate by Contract Type", fontweight="bold")
ax1.set_xlabel("Churn Rate (%)")
ax1.set_ylabel("")
for i, v in enumerate(ct_pct["Yes"].sort_values()):
    ax1.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=10)

# 2c. Tenure distribution by churn
ax2 = fig.add_subplot(gs[0, 2])
for label, grp in df.groupby("Churn"):
    ax2.hist(grp["tenure"], bins=30, alpha=0.65,
             label=f"Churn={label}", color=PALETTE[label], edgecolor="white")
ax2.set_title("Tenure Distribution by Churn", fontweight="bold")
ax2.set_xlabel("Tenure (months)")
ax2.set_ylabel("Customers")
ax2.legend()

# 2d. Monthly charges by churn
ax3 = fig.add_subplot(gs[1, 0])
df.boxplot(column="MonthlyCharges", by="Churn", ax=ax3,
           patch_artist=True,
           boxprops=dict(facecolor="#EEEDFE"),
           medianprops=dict(color="#3C3489", linewidth=2))
ax3.set_title("Monthly Charges by Churn", fontweight="bold")
ax3.set_xlabel("Churn")
ax3.set_ylabel("Monthly Charges (€)")
plt.sca(ax3)
plt.title("Monthly Charges by Churn")

# 2e. Churn rate by internet service
ax4 = fig.add_subplot(gs[1, 1])
inet = df.groupby(["InternetService", "Churn"]).size().unstack(fill_value=0)
inet_pct = inet.div(inet.sum(axis=1), axis=0) * 100
inet_pct["Yes"].sort_values().plot(kind="barh", ax=ax4,
                                    color="#534AB7", edgecolor="white")
ax4.set_title("Churn Rate by Internet Service", fontweight="bold")
ax4.set_xlabel("Churn Rate (%)")
ax4.set_ylabel("")
for i, v in enumerate(inet_pct["Yes"].sort_values()):
    ax4.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=10)

# 2f. Churn rate by payment method
ax5 = fig.add_subplot(gs[1, 2])
pay = df.groupby(["PaymentMethod", "Churn"]).size().unstack(fill_value=0)
pay_pct = pay.div(pay.sum(axis=1), axis=0) * 100
pay_pct["Yes"].sort_values().plot(kind="barh", ax=ax5,
                                   color="#D85A30", edgecolor="white")
ax5.set_title("Churn Rate by Payment Method", fontweight="bold")
ax5.set_xlabel("Churn Rate (%)")
ax5.set_ylabel("")
for i, v in enumerate(pay_pct["Yes"].sort_values()):
    ax5.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=10)

plt.tight_layout()
plt.savefig("outputs/01_eda.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[✓] EDA plot saved → outputs/01_eda.png")

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING & PREPROCESSING
# ─────────────────────────────────────────────

data = df.drop(columns=["customerID"]).copy()

# Binary encode target
data["Churn"] = (data["Churn"] == "Yes").astype(int)

# Encode categoricals
le = LabelEncoder()
cat_cols = data.select_dtypes(include="object").columns
for col in cat_cols:
    data[col] = le.fit_transform(data[col])

# Derived features
data["charges_per_month"] = np.where(
    data["tenure"] > 0, data["TotalCharges"] / data["tenure"], data["MonthlyCharges"]
)
data["high_value"] = (data["MonthlyCharges"] > data["MonthlyCharges"].median()).astype(int)
data["long_tenure"] = (data["tenure"] > 24).astype(int)

print(f"\n[✓] Features after engineering: {data.shape[1] - 1}")

X = data.drop(columns=["Churn"])
y = data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print(f"    Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 4. MODEL TRAINING & COMPARISON
# ─────────────────────────────────────────────

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    "Random Forest":        RandomForestClassifier(n_estimators=200, random_state=SEED),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=200, random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results = {}

print("\n── Cross-Validation Results (5-fold) ──────────────────")
for name, model in models.items():
    X_tr = X_train_sc if name == "Logistic Regression" else X_train
    scores = cross_val_score(model, X_tr, y_train, cv=cv, scoring="roc_auc")
    results[name] = scores
    print(f"  {name:<25} AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# Best model: Gradient Boosting
best_model = models["Gradient Boosting"]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\n── Test Set — Gradient Boosting ───────────────────────")
print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))
print(f"  ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# ─────────────────────────────────────────────
# 5. MODEL EVALUATION PLOTS
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Evaluation — Gradient Boosting Classifier",
             fontsize=13, fontweight="bold")

# 5a. Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"],
            linewidths=0.5, cbar=False)
axes[0].set_title("Confusion Matrix", fontweight="bold")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")

# 5b. ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)
axes[1].plot(fpr, tpr, color="#534AB7", lw=2, label=f"AUC = {auc:.3f}")
axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
axes[1].fill_between(fpr, tpr, alpha=0.08, color="#534AB7")
axes[1].set_title("ROC Curve", fontweight="bold")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")

# 5c. Feature importance (top 12)
feat_imp = pd.Series(best_model.feature_importances_, index=X.columns)
top12 = feat_imp.nlargest(12).sort_values()
axes[2].barh(top12.index, top12.values, color="#1D9E75", edgecolor="white")
axes[2].set_title("Top 12 Feature Importances", fontweight="bold")
axes[2].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("outputs/02_model_evaluation.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[✓] Evaluation plot saved → outputs/02_model_evaluation.png")

# ─────────────────────────────────────────────
# 6. BUSINESS INSIGHTS
# ─────────────────────────────────────────────

print("\n── Business Insights ──────────────────────────────────")

# Churn risk segmentation
risk_df = X_test.copy()
risk_df["churn_probability"] = y_prob
risk_df["actual_churn"] = y_test.values
risk_df["risk_segment"] = pd.cut(
    risk_df["churn_probability"],
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

seg_summary = risk_df.groupby("risk_segment").agg(
    customers=("churn_probability", "count"),
    avg_churn_prob=("churn_probability", "mean"),
    actual_churn_rate=("actual_churn", "mean")
).round(3)
print("\n  Risk Segmentation:\n", seg_summary.to_string())

high_risk = risk_df[risk_df["risk_segment"] == "High Risk"]
print(f"\n  High-risk customers    : {len(high_risk):,}")
print(f"  Avg churn probability  : {high_risk['churn_probability'].mean():.1%}")

print("\n  Key churn drivers identified:")
for feat, imp in feat_imp.nlargest(5).items():
    print(f"    • {feat:<25} importance: {imp:.4f}")

# ─────────────────────────────────────────────
# 7. SUMMARY
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("SUMMARY")
print("=" * 55)
print(f"  Dataset       : 7,043 customers, 18 features")
print(f"  Best model    : Gradient Boosting")
print(f"  ROC-AUC       : {auc:.4f}")
print(f"  Outputs saved : outputs/01_eda.png")
print(f"                  outputs/02_model_evaluation.png")
print("\n  Run complete.")
