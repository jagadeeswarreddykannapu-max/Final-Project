import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import pandas as pd
# Load demand data
df = pd.read_csv('demand_data.csv')
X = df[['price', 'promo', 'lag_7', 'day_of_week', 'month']]
y = df['demand']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# Train XGBoost model
model = xgb.XGBRegressor(
n_estimators=100,
learning_rate=0.1,
max_depth=5,
subsample=0.8,
colsample_bytree=0.8,
random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
import numpy as np
import matplotlib.pyplot as plt
# Get feature importance
importance = model.feature_importances_
feature_names = X.columns
# Sort by importance
indices = np.argsort(importance)[::-1]
# Plot
plt.figure(figsize=(10, 6))
plt.bar(range(len(importance)), importance[indices])
plt.xticks(range(len(importance)), [feature_names[i] for i in indices],
rotation=45)
plt.xlabel('Features')
plt.ylabel('Importance Score')
plt.title('XGBoost Feature Importance for Demand Forecasting')
plt.tight_layout()
plt.savefig('feature_importance.png')
# Print top 3 features
for i in range(3):
    print(f"{feature_names[indices[i]]}: {importance[indices[i]]:.3f}")



from sklearn.model_selection import GridSearchCV
# Define parameter grid
param_grid = {
'n_estimators': [50, 100, 200],
'max_depth': [3, 5, 7],
'learning_rate': [0.01, 0.1, 0.3],
'subsample': [0.7, 0.8, 0.9]
}
# Grid search with cross-validation
xgb_model = xgb.XGBRegressor(random_state=42)
grid_search = GridSearchCV(
xgb_model,
param_grid,
cv=5,
scoring='neg_mean_absolute_error',
n_jobs=-1
)
grid_search.fit(X_train, y_train)
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV MAE: {-grid_search.best_score_:.2f}")


import shap
import xgboost as xgb
# Train XGBoost model (from earlier)
model = xgb.XGBRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
# Explain predictions using SHAP
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
# Summary plot (global feature importance)
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig('shap_summary.png', bbox_inches='tight', dpi=300)
# Explain single prediction (local explanation)
i = 0 # First test sample
shap.force_plot(
explainer.expected_value,
shap_values[i,:],
X_test.iloc[i,:],
matplotlib=True,
show=False
)
plt.savefig('shap_force_plot.png', bbox_inches='tight', dpi=300)


import shap
# Waterfall plot for a single prediction
i = 5 # Example: 6th test sample
shap.waterfall_plot(
    shap.Explanation(
            values=shap_values[i],
            base_values=explainer.expected_value,
            data=X_test.iloc[i],
            feature_names=X_test.columns.tolist()
),
show=False
)
plt.savefig('shap_waterfall.png', bbox_inches='tight', dpi=300)
plt.close()
print(f"Baseline prediction: {explainer.expected_value:.2f}")
print(f"Final prediction: {model.predict(X_test.iloc[[i]])[0]:.2f}")
print(f"Actual value: {y_test.iloc[i]:.2f}")
