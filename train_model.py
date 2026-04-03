"""
train_model.py
==============
Generates a synthetic loan dataset, trains three classifiers,
selects the best one, and saves model.pkl + scaler.pkl.

Run once before launching the Streamlit app:
    python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Synthetic Dataset
# ─────────────────────────────────────────────────────────────────────────────
def generate_dataset(n: int = 1000) -> pd.DataFrame:
    """
    Create a synthetic loan dataset with realistic approval rules.

    Features
    --------
    Age, Gender, Income, Loan_Amount, Credit_Score,
    Employment_Status, Marital_Status

    Target
    ------
    Loan_Approved: 1 = Approved, 0 = Rejected
    """
    genders          = np.random.choice(['Male', 'Female'], n)
    ages             = np.random.randint(21, 65, n)
    incomes          = np.random.randint(20_000, 150_000, n)
    loan_amounts     = np.random.randint(5_000, 500_000, n)
    credit_scores    = np.random.randint(300, 850, n)
    emp_statuses     = np.random.choice(['Employed', 'Self-Employed', 'Unemployed'], n)
    marital_statuses = np.random.choice(['Single', 'Married', 'Divorced'], n)

    # Rule-based approval logic (mimics real-world decisions)
    approved = []
    for i in range(n):
        score = 0
        # Credit score contribution
        if credit_scores[i] >= 700:
            score += 2
        elif credit_scores[i] >= 600:
            score += 1
        else:
            score -= 2

        # Income contribution
        if incomes[i] >= 60_000:
            score += 2
        elif incomes[i] >= 35_000:
            score += 1
        else:
            score -= 1

        # Employment contribution
        if emp_statuses[i] == 'Employed':
            score += 1
        elif emp_statuses[i] == 'Unemployed':
            score -= 1

        # Debt-to-income check
        if loan_amounts[i] > incomes[i] * 5:
            score -= 1
        else:
            score += 1

        # Age check
        if ages[i] >= 25:
            score += 1

        approved.append(1 if score >= 2 else 0)

    return pd.DataFrame({
        'Age':               ages,
        'Gender':            genders,
        'Income':            incomes,
        'Loan_Amount':       loan_amounts,
        'Credit_Score':      credit_scores,
        'Employment_Status': emp_statuses,
        'Marital_Status':    marital_statuses,
        'Loan_Approved':     approved,
    })


# ─────────────────────────────────────────────────────────────────────────────
# 2. Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and encode categorical columns.

    Missing numerics  → filled with column median
    Categorical cols  → Label Encoded (consistent mapping)
    """
    df = df.copy()

    # Fill missing numeric values
    for col in ['Income', 'Credit_Score']:
        df[col] = df[col].fillna(df[col].median())

    # Label-encode categorical columns
    le = LabelEncoder()
    for col in ['Gender', 'Employment_Status', 'Marital_Status']:
        df[col] = le.fit_transform(df[col].astype(str))

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Training
# ─────────────────────────────────────────────────────────────────────────────
def train_and_save():
    print("=" * 55)
    print("  Loan Approval Prediction – Model Training")
    print("=" * 55)

    # Generate and preprocess data
    print("\n[1/4] Generating synthetic dataset (n=1000)…")
    df = generate_dataset(1000)
    df = preprocess(df)
    print(f"      Class balance: {df['Loan_Approved'].value_counts().to_dict()}")

    # Split features / target
    X = df.drop('Loan_Approved', axis=1)
    y = df['Loan_Approved']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numerical features
    print("\n[2/4] Scaling features with StandardScaler…")
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM':                 SVC(probability=True, random_state=42, kernel='rbf'),
        'Decision Tree':       DecisionTreeClassifier(random_state=42, max_depth=6),
    }

    # Train all models and compare
    print("\n[3/4] Training models…\n")
    best_model, best_acc = None, 0
    results = {}

    for name, m in models.items():
        m.fit(X_train_s, y_train)
        preds = m.predict(X_test_s)
        acc   = accuracy_score(y_test, preds)
        results[name] = round(acc * 100, 2)
        marker = " ← best" if acc > best_acc else ""
        print(f"  {name:<25} Accuracy: {acc*100:.2f}%{marker}")
        if acc > best_acc:
            best_acc, best_model = acc, m

    print(f"\n  Selected: {type(best_model).__name__} ({best_acc*100:.2f}%)")
    print("\n  Classification Report:")
    print(classification_report(y_test, best_model.predict(X_test_s)))

    # Save artifacts
    print("[4/4] Saving artifacts…")
    joblib.dump(best_model, 'model.pkl')
    joblib.dump(scaler,     'scaler.pkl')
    joblib.dump(results,    'model_results.pkl')
    print("  ✅  model.pkl  saved")
    print("  ✅  scaler.pkl saved")
    print("  ✅  model_results.pkl saved")
    print("\nDone! You can now run:  streamlit run app.py\n")


if __name__ == "__main__":
    train_and_save()
