# logistic_delivery_from_image.py
"""
Logistic regression tailored to:
  /mnt/data/delivery-distance-weekday-supplierscore-weatherindex.csv

- Auto-detects binary target column (e.g., 'delivery', 'on_time', etc.)
- Uses distance, supplier_score, weekday, weather_index if present; otherwise uses numeric columns.
- Produces confusion matrix, classification report, ROC curve.
- Saves model and scaler to /mnt/data/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import joblib, os, sys

FNAME = "/mnt/data/delivery-distance-weekday-supplierscore-weatherindex.csv"
if not os.path.exists(FNAME):
    raise FileNotFoundError(f"File not found: {FNAME}")

# 1) Load data
df = pd.read_csv(FNAME)
print("Loaded data shape:", df.shape)
print("Columns:", df.columns.tolist())

# 2) Auto-detect target column (common names or binary column)
possible_targets = ['on_time','ontime','on time','delivered','delivered_on_time',
                    'on_time_flag','on_time_delivery','on-time','delivery','status']
target_col = None
for t in possible_targets:
    if t in df.columns:
        target_col = t
        break

if target_col is None:
    # look for a binary numeric or yes/no column
    for col in df.columns:
        unique = df[col].dropna().unique()
        lowered = set([str(u).lower() for u in unique])
        if len(unique) <= 3 and lowered.issubset({'0','1','true','false','yes','no'}):
            target_col = col
            print(f"Auto-detected binary target: {target_col}")
            break

if target_col is None:
    raise ValueError("Could not detect a binary target column. Please ensure the CSV contains a binary target (e.g., 'on_time' or 'delivery').")

print("Using target column:", target_col)

# 3) Prepare target y
y = df[target_col].copy()

def to_binary(series):
    s = series.copy()
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(int)
    s = s.astype(str).str.strip().str.lower()
    positives = {'1','true','t','yes','y','on','ontime','on_time','delivered'}
    negatives = {'0','false','f','no','n','late','delayed'}
    return s.map(lambda v: 1 if v in positives else (0 if v in negatives else np.nan))

y = to_binary(y)
if y.isna().any():
    mask = ~y.isna()
    print(f"Dropping {len(y)-mask.sum()} rows with unparsable target values.")
    df = df.loc[mask].copy()
    y = y.loc[mask].copy()

# 4) Select feature columns (prefer those matching the slide/file)
preferred = ['distance','supplier_score','supplier_score','supplier_score','supplier_score',
             'supplier_score','supplier_score','supplier_score','supplier_score','weather_index','weatherindex','weekday']
# Note: above repeated supplier strings harmless — we'll check lowercased names
candidates = {c.lower(): c for c in df.columns}
feature_cols = []
wanted = ['distance', 'supplier_score', 'supplier_score', 'supplier_score', 'supplier_rating', 'supplier_score',
          'supplier_score', 'supplier_score', 'weekday', 'weather_index', 'weatherindex', 'weather']
for name in wanted:
    if name in candidates and candidates[name] not in feature_cols:
        feature_cols.append(candidates[name])

# If we didn't find any preferred features, use all numeric columns except the target
if not feature_cols:
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns.tolist() if c != target_col]

print("Selected feature columns:", feature_cols)
if not feature_cols:
    raise ValueError("No features detected. Please check CSV columns.")

X = df[feature_cols].copy()

# 5) Preprocessing: fill numeric, encode categorical (weekday), scale numeric
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

# Treat weekday-like columns as categorical
for c in X.columns:
    if 'weekday' in c.lower() or 'day_of_week' in c.lower() or 'day' == c.lower():
        if c not in cat_cols:
            cat_cols.append(c)
        if c in num_cols:
            num_cols.remove(c)

# Fill numeric values
if num_cols:
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# One-hot encode categorical columns
if cat_cols:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# Scale numeric features
scaler = StandardScaler()
if num_cols:
    # After get_dummies, num_cols may not match columns order — re-evaluate
    num_cols_present = [c for c in num_cols if c in X.columns]
    if num_cols_present:
        X[num_cols_present] = scaler.fit_transform(X[num_cols_present])

print("Feature matrix shape after preprocessing:", X.shape)

# 6) Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y.astype(int), test_size=0.3, random_state=42, stratify=y)
print("Train/Test sizes:", X_train.shape, X_test.shape)

# 7) Fit logistic regression
model = LogisticRegression(solver='liblinear', max_iter=1000)
model.fit(X_train, y_train)

# Coefficients (sorted by absolute value)
coef_df = pd.DataFrame({'feature': X.columns, 'coefficient': model.coef_[0]})
coef_df = coef_df.reindex(coef_df.coefficient.abs().sort_values(ascending=False).index)
print("\nTop coefficients:")
print(coef_df.head(20).to_string(index=False))

# 8) Predictions and evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
auc = roc_auc_score(y_test, y_prob)
print(f"\nROC AUC: {auc:.4f}")

# 9) Plots (matplotlib only, one plot each)
# Confusion matrix
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion Matrix')
plt.colorbar()
ticks = np.arange(cm.shape[0])
plt.xticks(ticks, [f'Pred {i}' for i in range(cm.shape[1])])
plt.yticks(ticks, [f'Actual {i}' for i in range(cm.shape[0])])
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'), ha="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}')
plt.plot([0,1],[0,1],'--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()

# 10) Save model and scaler
joblib.dump(model, "/mnt/data/logistic_model.joblib")
joblib.dump(scaler, "/mnt/data/scaler.joblib")
print("Saved model and scaler to /mnt/data/")

# End



