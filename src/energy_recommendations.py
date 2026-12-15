import pandas as pd
forecast = pd.read_csv("models/24_hour_cost_forecast.csv")
high_threshold = forecast["predicted_energy"].quantile(0.75)
low_threshold = forecast["predicted_energy"].quantile(0.25)
high_usage = forecast[forecast["predicted_energy"] >= high_threshold]
low_usage = forecast[forecast["predicted_energy"] <= low_threshold]
average_energy = forecast["predicted_energy"].mean()
peak_energy = forecast["predicted_energy"].max()
lowest_energy = forecast["predicted_energy"].min()
print("\n"+"="*50)
print("energy saving recommendation system")
print("="*50)
print(f"\n Average predicted consumption:{average_energy:.2f}kwh")
print(f"peak predicted consumption:{peak_energy:.2f}kwh")
print(f"Lowest predicted consumption:{lowest_energy:.2f}kwh")
print("\nHIGH CONSUMPTION PERIODS")
print("-"*55)
for _, row in high_usage.iterrows():
    print(
        f"{row['timestamp']} | "
        f"Energy: {row['predicted_energy']:.2f}kwh |"
        f"Cost: {row['predicted_cost']:.2f}"
    )
print("\nEnergy saving recommendations")
print("-"*55)
print("1. Avoid running non-essential high-power equipment "
      "during peak consumption periods.")
print("2. Shift flexible loads such as EV charging, "
      "water heating and heavy equipment usage to "
      "lower-consumption periods.")
print("3. Monitor unusually high consumption periods "
      "for possible equipment inefficiency.")
print("4. Use the 24-hour forecast to plan electricity "
      "usage before peak demand occurs.")
peak_row = forecast.loc[forecast["predicted_energy"].idxmax()]
print(
    f"\n5. the highest predicted consumptionoccurs at"
    f"{peak_row['timestamp']}"
    f"({peak_row['predicted_energy']:.2f}kwh)."
)
print("\nlow consumption periods")
print("-"*55)
for _, row in low_usage.iterrows():
    print(
         f"{row['timestamp']} | "
        f"Energy: {row['predicted_energy']:.2f} kWh | "
        f"Cost: ₹{row['predicted_cost']:.2f}"
    )
print("\n" + "=" * 55)
print("Recommendation analysis completed successfully!")
print("=" * 55)