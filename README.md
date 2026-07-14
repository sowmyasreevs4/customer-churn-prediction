# Customer Churn Prediction 📉

Predicting which telecom customers are likely to churn using machine learning — from raw data to business recommendations.

**Author:** Sowmya Sree Vempalli Suresh  
**Tools:** Python · Pandas · Scikit-learn · Matplotlib · Seaborn  
**Model:** Gradient Boosting Classifier · ROC-AUC: 0.77

---

## Problem Statement

Customer churn is one of the most costly problems in the telecom industry. Acquiring a new customer costs 5–7× more than retaining an existing one. This project builds a machine learning pipeline that identifies high-risk customers before they leave, enabling targeted retention campaigns.

**Business question:** *Which customers are most likely to churn in the next billing cycle, and why?*

---

## Dataset

- **Source:** Telco Customer Churn dataset
- **Size:** 7,043 customers · 18 features
- **Target:** `Churn` (Yes / No) — 26.3% churn rate (class imbalance handled)

**Key features:**
| Feature | Type | Description |
|---|---|---|
| `Contract` | Categorical | Month-to-month / One year / Two year |
| `tenure` | Numeric | Months with the company |
| `MonthlyCharges` | Numeric | Monthly bill amount |
| `InternetService` | Categorical | DSL / Fiber optic / None |
| `PaymentMethod` | Categorical | Electronic check / Credit card / etc. |

---

## Project Structure

```
customer-churn-prediction/
│
├── data/
│   └── telco_churn.csv          # Dataset (7,043 rows)
│
├── outputs/
│   ├── 01_eda.png               # Exploratory data analysis charts
│   └── 02_model_evaluation.png  # Confusion matrix, ROC curve, feature importance
│
├── churn_prediction.py          # Main script — EDA, modelling, evaluation
├── requirements.txt             # Python dependencies
└── README.md
```

---

## Methodology

### 1. Exploratory Data Analysis
- Churn rate breakdown by contract type, internet service, payment method
- Tenure and monthly charges distributions for churned vs. retained customers
- Identified that **month-to-month contracts** and **fiber optic internet** are the strongest churn signals

### 2. Feature Engineering
- Encoded all categorical variables with `LabelEncoder`
- Created derived features: `charges_per_month`, `high_value`, `long_tenure`
- Scaled features for Logistic Regression using `StandardScaler`

### 3. Model Comparison (5-fold cross-validation)

| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.751 |
| Random Forest | 0.763 |
| **Gradient Boosting** | **0.778** ✓ |

Gradient Boosting selected as best model.

### 4. Evaluation (Test Set)
- **ROC-AUC: 0.77**
- Precision/Recall/F1 for churned class: 0.54 / 0.34 / 0.42
- Risk segmentation: Low / Medium / High churn probability buckets

---

## Key Findings

| Driver | Impact |
|---|---|
| Contract type | Strongest predictor — month-to-month customers churn at 3× the rate of two-year contract holders |
| Tenure | Customers in first 12 months are highest risk |
| Monthly charges | Higher bills correlate with increased churn |
| Internet service | Fiber optic customers churn significantly more than DSL |
| Payment method | Electronic check users show higher churn tendency |

### Risk Segmentation

| Segment | Customers | Avg Churn Probability |
|---|---|---|
| Low Risk | 824 | 12% |
| Medium Risk | 467 | 43% |
| High Risk | 118 | 68% |

---

## Business Recommendations

1. **Prioritise contract upgrades** — offer incentives to move month-to-month customers to annual contracts; this is the single highest-impact retention action
2. **Early intervention programme** — flag customers in their first 12 months for proactive outreach
3. **Review fiber optic pricing** — high churn among fiber users suggests a price-value mismatch
4. **Target high-risk segment** — 118 high-risk customers identified; a targeted campaign retaining even 40% of these prevents significant revenue loss

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/sowmyasreevs4/customer-churn-prediction.git
cd customer-churn-prediction

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python churn_prediction.py
```

---

## Output Visualisations

**EDA (`outputs/01_eda.png`)**
- Churn distribution, churn by contract type, tenure histogram, monthly charges boxplot, churn by internet service and payment method

**Model Evaluation (`outputs/02_model_evaluation.png`)**
- Confusion matrix, ROC curve (AUC = 0.77), top 12 feature importances

---

## Skills Demonstrated

`Python` `Pandas` `NumPy` `Scikit-learn` `Matplotlib` `Seaborn`  
`EDA` `Feature Engineering` `Classification` `Model Evaluation` `Cross-Validation`  
`Business Communication` `Data Storytelling`
