import pandas as pd
df = pd.read_csv("data/energy.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df=df.sort_values("timestamp").reset_index(drop=True)
TARIFF_PER_KWH = 8.0
df["energy_cost"] = df["building_1"] * TARIFF_PER_KWH
total_energy = df["building_1"].sum()
total_cost = df["energy_cost"].sum()
average_hourly_energy = df["building_1"].mean()
estimated_daily_energy = average_hourly_energy * 24
estimated_daily_cost = estimated_daily_energy * TARIFF_PER_KWH
estimated_monthly_cost = estimated_daily_cost * 30
print("\nENERGY COST ESTIMATION")
print("-------------------------")
print(f"Tariff: {TARIFF_PER_KWH:.2f} per kwh")
print(f"\nTotal recorded energy: {total_energy:.2f}kwh")
print(f"Total recorded cost: {total_cost:.2f}")
print(f"\nAverage hourly consumption: {average_hourly_energy:.2f}kwh")
print(f"\nEstimated daily consumption: {estimated_daily_energy:.2f}kwh")
print(f"Estimated daily cost: {estimated_daily_cost:.2f}")
print(f"\nEstimated monthly cost: {estimated_monthly_cost:.2f}")