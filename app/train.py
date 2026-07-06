import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
# from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

df = pd.read_csv("data/kc_house_data.csv")

# Feature engineering 
df['total_rooms'] = df['bedrooms'] + df['bathrooms']
df['living_quality'] = df['grade'] * df['sqft_living']
df['sqft_per_room'] = df['sqft_living'] / (df['total_rooms'] + 1)
df['house_age'] = 2026 - df['yr_built']

df['price'] = np.log1p(df['price'])

X = df[[
    'bedrooms',
    'bathrooms',
    'sqft_living',
    'sqft_lot',
    'floors',
    'waterfront',
    'view',
    'condition',
    'grade',
    'sqft_above',
    'sqft_basement',
    'lat',
    'long',
    'sqft_living15',
    'sqft_lot15',

    # engineered features
    'total_rooms',
    'living_quality',
    'sqft_per_room',
    'house_age'
]]

print(X.head())

y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# model = LinearRegression()

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction in log
predictions_log = model.predict(X_test)

# Convert predictions back to original scale
predictions = np.expm1(predictions_log)
y_test_actual = np.expm1(y_test)

comparison_df = pd.DataFrame({
    'Actual': y_test_actual.values,
    'Predicted': predictions
})

print(comparison_df.head())

mae = mean_absolute_error(y_test_actual, predictions)
print("Mean Absolute Error:", mae)

mse = mean_squared_error(y_test_actual, predictions)
print("Mean Squared Error:", mse)

r2 = r2_score(y_test_actual, predictions)
print("R-squared:", r2)

feature_names = X.columns.tolist()

model_info = {
    "model": "Linear Regression",
    "features": X.columns.tolist(),
    "target": "price (log1p)",
    "r2": r2,
    "mae": mae
}

joblib.dump(model, "model/house_price_model.pkl")
joblib.dump(feature_names, "model/feature_names.pkl")
joblib.dump(model_info, "model/model_info.pkl")

print("Model saved successfully.")