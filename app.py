# ==========================================
# Supply Chain ML Dashboard - Streamlit App
# ==========================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score

# -----------------------
# Streamlit config
# -----------------------
st.set_page_config(
    page_title="Supply Chain ML Dashboard",
    layout="wide"
)

st.title("📦 Supply Chain Fraud & Late Delivery Dashboard")

# -----------------------
# 1. Load data
# -----------------------
@st.cache_data
def load_and_prepare_data():
    df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin1")

    # Targets
    df["fraud"] = np.where(df.get("Order Status") == "SUSPECTED_FRAUD", 1, 0)
    df["late_delivery"] = np.where(df.get("Delivery Status") == "Late delivery", 1, 0)

    df_clean = df.copy(deep=True)

    cols_to_drop = [
        "Order Status", "Delivery Status",
        "Order Id", "Customer Id", "Customer Email",
        "Product Name", "Order Item Id"
    ]
    cols_to_drop = [c for c in cols_to_drop if c in df_clean.columns]
    df_clean.drop(columns=cols_to_drop, inplace=True)

    # Drop all-NaN columns
    df_clean.dropna(axis=1, how="all", inplace=True)

    # Fill NaNs
    for col in df_clean.columns:
        if df_clean[col].dtype == "O":
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        else:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # Encode categoricals
    cat_cols = df_clean.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col])

    return df_clean

df_clean = load_and_prepare_data()

# -----------------------
# 2. Features & scaling
# -----------------------
target_cols = ["fraud", "late_delivery"]
feature_cols = [c for c in df_clean.columns if c not in target_cols]

X = df_clean[feature_cols].values
y_fraud = df_clean["fraud"].values
y_late = df_clean["late_delivery"].values

var_sel = VarianceThreshold(0.0)
X = var_sel.fit_transform(X)
feature_cols = np.array(feature_cols)[var_sel.get_support()]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------
# 3. Models
# -----------------------
def create_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "L1 Logistic (Lasso)": LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    for name, model in create_models().items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred)
        }
    return results

# -----------------------
# 4. Train/Test Split Selector
# -----------------------
st.sidebar.header("⚙️ Settings")

split_choice = st.sidebar.selectbox(
    "Train-Test Split",
    ["80-20", "70-30"]
)

test_size = 0.2 if split_choice == "80-20" else 0.3

# -----------------------
# 5. Run models
# -----------------------
X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
    X_scaled, y_fraud, test_size=test_size, random_state=42, stratify=y_fraud
)

X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
    X_scaled, y_late, test_size=test_size, random_state=42, stratify=y_late
)

fraud_results = evaluate_models(X_train_f, X_test_f, y_train_f, y_test_f)
late_results = evaluate_models(X_train_l, X_test_l, y_train_l, y_test_l)

# -----------------------
# 6. Results Table
# -----------------------
st.header("📊 Model Performance Comparison")

rows = []
for model in fraud_results.keys():
    rows.append([
        model,
        fraud_results[model]["Accuracy"],
        fraud_results[model]["Recall"],
        fraud_results[model]["F1"],
        late_results[model]["Accuracy"],
        late_results[model]["Recall"],
        late_results[model]["F1"]
    ])

results_df = pd.DataFrame(rows, columns=[
    "Model",
    "Accuracy (Fraud)", "Recall (Fraud)", "F1 (Fraud)",
    "Accuracy (Late)", "Recall (Late)", "F1 (Late)"
])

st.dataframe(results_df, use_container_width=True)

# -----------------------
# 7. Feature Importance
# ----
