import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("data/energy.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
df["rolling_mean"] = (df["building_1"].rolling(window=24).mean())
df["rolling_std"] = (df["building_1"].rolling(window=24).std())
df["upper_bound"] = (df["rolling_mean"] + 2* df["rolling_std"])
df["lower_bound"] = (df["rolling_mean"] - 2* df["rolling_std"])
df["anomaly"] = ( 
    (df["building_1"] > df["upper_bound"]) |
    (df["building_1"] < df["lower_bound"])
)
df = df.dropna().reset_index(drop=True)
print("\nENERGY ANOMALY DETECTION")
print("---------------------------")
print("Total Observations:", len(df))
print("Anomalies detected:", df["anomaly"].sum())
print("\nAnomaly timestamps:")
print(
    df.loc[
        df["anomaly"],
        ["timestamp", "building_1"]
    ].head(10)
)
plt.figure(figsize=(14,6))
plt.plot(
    df["timestamp"],
    df["building_1"],
    label="Energy Consumption"
)

plt.scatter(
    df.loc[df["anomaly"], "timestamp"],
    df.loc[df["anomaly"], "building_1"],
    label="Anomaly",
    s=40
)
plt.plot(
    df["timestamp"],
    df["upper_bound"],
    linestyle="--",
    label="Upper threshold"
)
plt.plot(
    df["timestamp"],
    df["upper_bound"],
    linestyle="--",
    label="Upper threshold"
)
plt.plot(
    df["timestamp"],
    df["lower_bound"],
    linestyle="--",
    label="Lower threshold"
)
plt.title("Energy Consumption Anomaly Detection")
plt.xlabel("Time")
plt.ylabel("Energy Consumption")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("models/energy_anomalies.png")
print("\nAnomaly detection graph saved successfully!")
plt.show()