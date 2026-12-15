import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv("data/energy.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month
df["previous_hour"] = df["building_1"].shift(1)
df["previous_2_hours"] = df["building_1"].shift(2)
df["previous_24_hours"] = df["building_1"].shift(24)
df["rolling_24h"] = (df["building_1"].shift(1).rolling(24).mean())
df["is_weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)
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
working_df = df.copy()
predictions = []
timestamps = []
for i in range(24):
    latest = working_df.iloc[-1]
    next_timestamp = latest["timestamp"] + pd.Timedelta(hours=1)
    next_hour = next_timestamp.hour
    next_day_of_week = next_timestamp.dayofweek
    next_month = next_timestamp.month
    next_is_weekend = int(next_day_of_week >= 5)
    previous_hour = latest["building_1"]
    previous_2_hours = working_df.iloc[-2]["building_1"]
    previous_24_hours = working_df.iloc[-24]["building_1"]
    rolling_24h = working_df["building_1"].iloc[-24:].mean()
    input_data = pd.DataFrame([{
        "hour": next_hour,
        "day_of_week": next_day_of_week,
        "month": next_month,
        "previous_hour": previous_hour,
        "previous_2_hours": previous_2_hours,
        "previous_24_hours": previous_24_hours,
        "rolling_24h": rolling_24h,
        "is_weekend": next_is_weekend
    }])
    prediction = model.predict(input_data[features])[0]
    predictions.append(prediction)
    timestamps.append(next_timestamp)
    new_row={
        "timestamp": next_timestamp,
        "building_1": prediction
    }
    working_df = pd.concat(
        [working_df, pd.DataFrame([new_row])],
        ignore_index = True
    )
print("\n24-HOUR ENERGY FORECAST")
print("---------------------")
for timestamp, prediction in zip(timestamps, predictions):
    print(
        f"(timestamp.strftime('%Y-%m-%d %H:%M')) ->  "
        f"{prediction:.2f}"
    )
plt.figure(figsize=(12,6))
plt.plot(
    timestamps,
    predictions,
    marker="o",
    label="predicted energy"
)
plt.title("24-HOUR ENERGY CONSUMPTION FORECAST")
plt.xlabel("Time")
plt.ylabel("Energy Consumption")
import matplotlib.dates as mdates
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%I:%M %p"))
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("models/24_hour_forecast.png")
print("\n24-hour forecast graph saved successfully!")
plt.show()