import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
df = pd.read_csv("data/energy.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month
df["previous_hour"] = df["building_1"].shift(1)
df["previous_2_hours"] = df["building_1"].shift(2)
df["previous_24_hours"] = df["building_1"].shift(24)
df["rolling_24h"] = (
    df["building_1"]
    .shift(1)
    .rolling(24)
    .mean()
)
df["is_weekend"] = (
    df["timestamp"].dt.dayofweek >= 5
).astype(int)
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
TARIFF_PER_KWH = 8.0
working_df = df.copy()
last_timestamp = working_df.iloc[-1]["timestamp"]
predictions = []
costs = []
timestamps = []
for i in range(24):
    next_timestamp = last_timestamp + pd.Timedelta(hours=1)
    next_hour = next_timestamp.hour
    next_day_of_week = next_timestamp.dayofweek
    next_month = next_timestamp.month
    next_is_weekend = int(next_day_of_week >= 5)
    previous_hour = working_df.iloc[-1]["building_1"]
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
    hourly_cost = prediction * TARIFF_PER_KWH

    predictions.append(prediction)
    costs.append(hourly_cost)
    timestamps.append(next_timestamp)
    new_row = pd.DataFrame([{
        "timestamp": next_timestamp,
        "building_1": prediction
    }])
    working_df = pd.concat(
        [working_df, new_row],
        ignore_index=True
    )
    last_timestamp = next_timestamp
total_predicted_energy = sum(predictions)
total_predicted_cost = sum(costs)
average_hourly_energy = total_predicted_energy / 24
average_hourly_cost = total_predicted_cost / 24
print("\n========================================")
print("      24-HOUR ELECTRICITY FORECAST")
print("========================================")
print(f"\nTotal predicted energy: {total_predicted_energy:.2f} kWh")
print(f"Total predicted electricity cost: ₹{total_predicted_cost:.2f}")
print(f"\nAverage hourly consumption: {average_hourly_energy:.2f} kWh")
print(f"Average hourly cost: ₹{average_hourly_cost:.2f}")
print("\nHourly Forecast:")
print("----------------------------------------")
for timestamp, energy, cost in zip(
    timestamps,
    predictions,
    costs
):
    print(
        f"{timestamp.strftime('%I:%M %p')} "
        f"| Energy: {energy:.2f} kWh "
        f"| Cost: ₹{cost:.2f}"
    )
forecast_df = pd.DataFrame({
    "timestamp": timestamps,
    "predicted_energy": predictions,
    "predicted_cost": costs
})
forecast_df.to_csv(
    "models/24_hour_cost_forecast.csv",
    index=False
)
plt.figure(figsize=(14, 7))
plt.plot(
    timestamps,
    costs,
    marker="o",
    label="Predicted electricity cost"
)
plt.title("24-HOUR ELECTRICITY COST FORECAST")
plt.xlabel("Time")
plt.ylabel("Estimated Cost (₹)")
plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter("%I:%M %p")
)
plt.gca().xaxis.set_major_locator(
    mdates.HourLocator(interval=2)
)
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(
    "models/24_hour_cost_forecast.png"
)
print("\n24-hour cost forecast graph saved successfully!")
plt.show() 