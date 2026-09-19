import pandas as pd

# Load the dataset
df = pd.read_csv("data/energy.csv")

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort by time
df = df.sort_values("timestamp")

# Create time-based features
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month

# Create previous-hour energy consumption
df["previous_hour"] = df["building_1"].shift(1)
df["previous_2_hours"] = df["building_1"].shift(2)
df["previous_24_hours"] = df["building_1"].shift(24)
df["rolling_24h"] = df["building_1"].shift(1).rolling(24).mean()
df["is_weekend"] = (df["timestamp"].dt.dayofweek >=5).astype(int)
# Remove the first row because it has no previous-hour value
df = df.dropna().reset_index(drop=True)

print(df.head())
print("\nColumns:")
print(df.columns)

print("\nNumber of rows:", len(df))
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import numpy as np
features = [
    "hour",
    "day_of_week",
    "month",
    "previous_hour",
    "previous_2_hours",
    "previous_24_hours",
    "rolling_24h",
    "is_weekend"]
x = df[features]
y = df["building_1"]
split_index = int(len(df)*0.8)
x_train = x.iloc[:split_index]
x_test = x.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]
print("\ntraining rows:", len(x_train))
print("Testing rows:", len(x_test))
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(x_train, y_train)
predictions = model.predict(x_test)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test,predictions))
print("\nModel Results:")
print("-----------")
print("MAE:",mae)
print("RMSE:",rmse)
import joblib
joblib.dump(model, "models/energy_model.pkl")
print("\nModel saved succesfully!")
import matplotlib.pyplot as plt
plt.figure(figsize=(12,6))
plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="predicted")
plt.title("Actual vs predicted energy consumption")
plt.xlabel("Time")
plt.ylabel("Energy consumption")
plt.legend()
plt.tight_layout()
plt.savefig("models/actual_vs_predicted.png")
plt.close()
print("prediction graph is saved successfully!")
xgb_model = XGBRegressor(
    n_estimators = 300,
    learning_rate = 0.05,
    max_depth =6,
    random_state = 42
)
xgb_model.fit(x_train,y_train)
xgb_predictions = xgb_model.predict(x_test)
xgb_mae = mean_absolute_error(y_test,xgb_predictions)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_predictions))
print("\nXGBoost Results:")
print("----------")
print("MAE:", xgb_mae)
print("RMSE:", xgb_rmse)
joblib.dump(xgb_model, "models/xgboost_energy_model.pkl")
print("XGBoost model saved successfully!")
