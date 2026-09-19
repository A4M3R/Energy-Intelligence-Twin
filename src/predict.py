import pandas as pd
import joblib
df = pd.read_csv("data/energy.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month
df["previous_hour"] = df["building_1"].shift(1)
df["previous_2_hours"] = df["building_1"].shift(2)
df["previous_24_hours"] = df["building_1"].shift(24)
df["rolling_24h"] = (df["building_1"].shift(1).rolling(24).mean())
df["is_weekend"]  = (df["timestamp"].dt.dayofweek >=5).astype(int)
df = df.dropna().reset_index(drop=True)
model = joblib.load("models/xgboost_energy_model.pkl")
features = [
    "hour",
    "day_of_week",
    "month",
    "previous_hour",
    "previous_2_hours",
    "previous_24_hours",
    "rolling_24h",
    "is_weekend"
]
latest_data = df.iloc[-1]
x_latest = df.loc[[df.index[-1]], features]
prediction = model.predict(x_latest)[0]
print("\n Energy consumption predictor")
print("--------------------------------")
print("Latest timestamp:", latest_data["timestamp"])
print("Current consumption:", latest_data["building_1"])
print("\nPredicted next hour consumption:")
print(f">>> {prediction:.2f}")