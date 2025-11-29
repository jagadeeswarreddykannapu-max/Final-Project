import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
# Simulated shipment data
df = pd.DataFrame({
'lead_time': [5, 7, 3, 12, 8, 6, 15, 4, 9, 11] * 20,
'distance_km': [120, 450, 80, 600, 300, 150, 750, 90, 400, 550] * 20,
'delayed': [0, 1, 0, 1, 0, 0, 1, 0, 1, 1] * 20})
X = df[['lead_time', 'distance_km']]
y = df['delayed']
# Single split
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.25, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")
# Output varies drastically with different random_state!
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
import numpy as np
# Same shipment dataset
X = df[['lead_time', 'distance_km']]
y = df['delayed']
# 5-Fold CV
model = RandomForestClassifier(n_estimators=100, random_state=42)
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"Fold accuracies: {scores}")
print(f"Mean accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")
# Example output:
# Fold accuracies: [0.775, 0.800, 0.750, 0.825, 0.775]
# Mean accuracy: 0.785 (+/- 0.026)

from sklearn.model_selection import TimeSeriesSplit
import pandas as pd
import numpy as np
# Simulated monthly demand data
dates = pd.date_range('2023-01-01', periods=24, freq='ME')
df_ts = pd.DataFrame({
'month': dates,
'demand': [120, 135, 142, 158, 165, 180, 195, 210, 225, 240,
250, 268, 275, 285, 295, 310, 320, 335, 345, 360, 370, 385, 395, 410],
'price': np.random.uniform(10, 20, 24),
'promo': np.random.binomial(1, 0.3, 24)})
X = df_ts[['price', 'promo']].values
y = df_ts['demand'].values
# Time-series split: 5 folds
tscv = TimeSeriesSplit(n_splits=5)
for i, (train_idx, test_idx) in enumerate(tscv.split(X)):
    print(f"Fold {i+1}:")
    print(f" Train months: {train_idx[0]+1} to {train_idx[-1]+1}")
    print(f" Test months:  {test_idx[0]+1} to {test_idx[-1]+1}")

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
model = GradientBoostingRegressor(n_estimators=50, random_state=42)
mae_scores = []
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mae_scores.append(mae)
print(f"MAE per fold: {mae_scores}")
print(f"Average MAE: {np.mean(mae_scores):.2f} units")
# Example output:
# MAE per fold: [12.5, 15.3, 10.8, 18.2, 14.6]
# Average MAE: 14.28 units
import pandas as pd
# Sample daily demand data
df = pd.DataFrame({
'date': pd.date_range('2024-01-01', periods=60, freq='D'),
'demand': [100, 105, 110, 108, 115, 120, 118, 125, 130, 128] * 6
})
# Create lag features
df['lag_1'] = df['demand'].shift(1)
df['lag_7'] = df['demand'].shift(7)
df['lag_30'] = df['demand'].shift(30)
# Create rolling mean (moving average)
df['rolling_mean_7'] = df['demand'].rolling(window=7).mean()
# Drop rows with NaN (first 30 days have incomplete lags)
df_clean = df.dropna()
print(df_clean.head())

import pandas as pd
df['date'] = pd.to_datetime(df['date'])
# Extract calendar features
df['day_of_week'] = df['date'].dt.dayofweek # 0=Monday
df['month'] = df['date'].dt.month
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['quarter'] = df['date'].dt.quarter
# Holiday indicator (manual or library)
holidays = ['2024-01-01', '2024-12-25']
df['is_holiday'] = df['date'].isin(pd.to_datetime(holidays)).astype(int)
print(df[['date', 'demand', 'day_of_week', 'is_weekend', 'is_holiday']].head())
# Simulated supplier shipment data
suppliers = pd.DataFrame({
'supplier_id': ['S1', 'S1', 'S1', 'S2', 'S2', 'S2'],
'delivery_date': pd.to_datetime(['2024-01-10', '2024-01-15',
'2024-01-20', '2024-01-12',
'2024-01-18', '2024-01-25']),
'promised_date': pd.to_datetime(['2024-01-09', '2024-01-14',
'2024-01-20', '2024-01-10',
'2024-01-17', '2024-01-24']),
'on_time': [0, 0, 1, 0, 0, 0]
})
# Calculate on-time delivery rate per supplier
supplier_stats = suppliers.groupby('supplier_id')['on_time'].agg([
'mean', 'count'
]).rename(columns={'mean': 'on_time_rate', 'count': 'total_shipments'})
print(supplier_stats)
import pandas as pd
# Daily sales data
df = pd.DataFrame({
'date': pd.date_range('2024-01-01', periods=90, freq='D'),
'sales': [50, 55, 60, 45, 70, 65, 80, 75] * 11 + [50, 55]
})
# Moving averages
df['ma_7'] = df['sales'].rolling(window=7).mean()
df['ma_30'] = df['sales'].rolling(window=30).mean()
# Exponentially weighted moving average (more weight on recent)
df['ewma_7'] = df['sales'].ewm(span=7, adjust=False).mean()
print(df[['date', 'sales', 'ma_7', 'ma_30', 'ewma_7']].tail(10))
# Plotting
plt.figure(figsize=(12,6))
plt.plot(df['date'], df['sales'], label='Daily Sales', marker='o', markersize=2)
plt.plot(df['date'], df['ma_7'], label='7-day MA', linewidth=2)
plt.plot(df['date'], df['ma_30'], label='30-day MA', linewidth=2)
plt.plot(df['date'], df['ewma_7'], label='7-day EMA', linewidth=2, linestyle='--')

plt.legend()
plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales and Moving Averages')
plt.tight_layout()
plt.show()
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
# Simulated shipment data with missing values
df = pd.DataFrame({
'shipment_id': range(1, 11),
'weight_kg': [10, 15, np.nan, 20, np.nan, 12, 18, np.nan, 14, 16],
'distance_km': [100, 200, 150, np.nan, 250, 180, np.nan, 220, 190, 210],
'cost': [50, 75, 60, 80, 90, 55, 85, 95, 65, 70]
})
# Strategy 1: Mean imputation
imputer_mean = SimpleImputer(strategy='mean')
df['weight_imputed_mean'] = imputer_mean.fit_transform(df[['weight_kg']])
# Strategy 2: KNN imputation (uses nearest neighbours)
imputer_knn = KNNImputer(n_neighbors=3)
df[['weight_imputed_knn', 'distance_imputed_knn']] = imputer_knn.fit_transform(
df[['weight_kg', 'distance_km']]
)
print(df[['weight_kg', 'weight_imputed_mean', 'weight_imputed_knn']].head())


import pandas as pd
import numpy as np
# Simulated order quantities
df = pd.DataFrame({
'order_id': range(1, 101),
'quantity': np.random.poisson(50, 100).tolist()
})
df.loc[95, 'quantity'] = 500 # Outlier: bulk order
# ----- Outlier detection (IQR) -----
Q1 = df['quantity'].quantile(0.25)
Q3 = df['quantity'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# boolean column marking outliers
df['is_outlier'] = (df['quantity'] < lower_bound) | (df['quantity'] > upper_bound)

# print the number of detected outliers
print(f"Outliers detected: {df['is_outlier'].sum()}")

# show the outlier rows (order_id and quantity)
print(df.loc[df['is_outlier'], ['order_id', 'quantity']])

# === Create a clean copy of the dataset you want to preprocess ===

df_features = pd.DataFrame({
    'lead_time': [5, 7, 3, 12, 8, 6, 15, 4, 9, 11] * 20,
    'distance_km': [120, 450, 80, 600, 300, 150, 750, 90, 400, 550] * 20
})

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

preprocessing_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

X = df_features[['lead_time', 'distance_km']].copy()
X_preprocessed = preprocessing_pipeline.fit_transform(X)

print("Original data (first 3 rows):")
print(X.head(3))
print("\nPreprocessed data (first 3 rows):")
print(X_preprocessed[:3])




