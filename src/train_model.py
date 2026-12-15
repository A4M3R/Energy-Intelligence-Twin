
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "energy.csv"
MODELS_DIR = PROJECT_ROOT / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("\n" + "=" * 60)
print("ENERGY CONSUMPTION MODEL TRAINING")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Make sure data/energy.csv exists in your project."
    )

df = pd.read_csv(DATA_PATH)

print(f"\nDataset loaded: {DATA_PATH}")
print(f"Original dataset shape: {df.shape}")

required_columns = ["timestamp", "building_1"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}\n"
        f"Available columns: {df.columns.tolist()}"
    )

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

df["building_1"] = pd.to_numeric(
    df["building_1"],
    errors="coerce"
)

df = df.dropna(subset=["timestamp", "building_1"])

df = df.sort_values("timestamp")

df = df.drop_duplicates(
    subset=["timestamp"],
    keep="last"
)

df = df.reset_index(drop=True)

if len(df) < 100:
    raise ValueError(
        "The dataset contains fewer than 100 usable rows. "
        "More data is needed for a meaningful train/test evaluation."
    )

print(f"Cleaned dataset shape: {df.shape}")
print(
    f"Date range: {df['timestamp'].min()} "
    f"to {df['timestamp'].max()}"
)


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

print("\nCreating features...")

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Previous consumption values
df["previous_hour"] = df["building_1"].shift(1)

df["previous_2_hours"] = (
    df["building_1"].shift(2)
)

df["previous_24_hours"] = (
    df["building_1"].shift(24)
)

# Average consumption over the previous 24 observations.
# shift(1) prevents the current target from entering this feature.
df["rolling_24h"] = (
    df["building_1"]
    .shift(1)
    .rolling(window=24)
    .mean()
)

feature_columns = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "previous_hour",
    "previous_2_hours",
    "previous_24_hours",
    "rolling_24h",
]

target_column = "building_1"

df = df.dropna(
    subset=feature_columns + [target_column]
).reset_index(drop=True)

X = df[feature_columns]
y = df[target_column]

if len(df) < 100:
    raise ValueError(
        "Too few rows remain after creating lag features."
    )

print(f"Features: {feature_columns}")
print(f"Usable rows: {len(df)}")


# ============================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\nSplitting dataset chronologically...")

# Preserve time order: no random shuffling.
n = len(df)

train_end = int(n * 0.70)
validation_end = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:validation_end]
y_val = y.iloc[train_end:validation_end]

X_test = X.iloc[validation_end:]
y_test = y.iloc[validation_end:]

test_timestamps = df["timestamp"].iloc[validation_end:]

print(f"Training rows:   {len(X_train)}")
print(f"Validation rows: {len(X_val)}")
print(f"Testing rows:    {len(X_test)}")


# ============================================================
# 5. TRAIN RANDOM FOREST MODEL
# ============================================================

print("\nTraining Random Forest model...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    max_features=1.0,
)

model.fit(X_train, y_train)

print("Model training completed!")


# ============================================================
# 6. VALIDATION EVALUATION
# ============================================================

print("\nEvaluating on validation data...")

val_predictions = model.predict(X_val)

validation_mae = mean_absolute_error(
    y_val,
    val_predictions
)

validation_rmse = np.sqrt(
    mean_squared_error(y_val, val_predictions)
)

print(f"Validation MAE:  {validation_mae:.4f}")
print(f"Validation RMSE: {validation_rmse:.4f}")


# ============================================================
# 7. FINAL MODEL TRAINING
# ============================================================

print("\nRetraining on training + validation data...")

X_train_val = pd.concat(
    [X_train, X_val],
    axis=0
)

y_train_val = pd.concat(
    [y_train, y_val],
    axis=0
)

final_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    max_features=1.0,
)

final_model.fit(X_train_val, y_train_val)

print("Final model ready!")


# ============================================================
# 8. FINAL TEST EVALUATION
# ============================================================

print("\nEvaluating on untouched test data...")

test_predictions = final_model.predict(X_test)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(f"Test MAE:  {test_mae:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")

print("=" * 60)


# ============================================================
# 9. SAVE MODEL
# ============================================================

model_path = MODELS_DIR / "best_energy_model.pkl"

joblib.dump(final_model, model_path)

print(f"\nModel saved to: {model_path}")


# ============================================================
# 10. SAVE METRICS
# ============================================================

metrics = pd.DataFrame(
    [
        {
            "Model": "Random Forest",
            "Validation_MAE": validation_mae,
            "Validation_RMSE": validation_rmse,
            "Test_MAE": test_mae,
            "Test_RMSE": test_rmse,
            "Training_Rows": len(X_train),
            "Validation_Rows": len(X_val),
            "Test_Rows": len(X_test),
        }
    ]
)

metrics_path = MODELS_DIR / "model_metrics.csv"

metrics.to_csv(
    metrics_path,
    index=False
)

print(f"Metrics saved to: {metrics_path}")


# ============================================================
# 11. SAVE ACTUAL VS PREDICTED DATA
# ============================================================

comparison = pd.DataFrame(
    {
        "timestamp": test_timestamps.to_numpy(),
        "actual": y_test.to_numpy(),
        "predicted": test_predictions,
    }
)

comparison_path = MODELS_DIR / "actual_vs_predicted.csv"

comparison.to_csv(
    comparison_path,
    index=False
)

print(f"Prediction comparison saved to: {comparison_path}")


# ============================================================
# 12. GENERATE ACTUAL VS PREDICTED GRAPH
# ============================================================

print("\nGenerating evaluation graph...")

plt.figure(figsize=(14, 6))

plt.plot(
    test_timestamps,
    y_test.to_numpy(),
    label="Actual Consumption",
    linewidth=1.5,
)

plt.plot(
    test_timestamps,
    test_predictions,
    label="Predicted Consumption",
    linewidth=1.5,
)

plt.title("Energy Consumption: Actual vs Predicted")
plt.xlabel("Timestamp")
plt.ylabel("Energy Consumption")
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plot_path = MODELS_DIR / "actual_vs_predicted.png"

plt.savefig(
    plot_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print(f"Graph saved to: {plot_path}")


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame(
    {
        "Feature": feature_columns,
        "Importance": final_model.feature_importances_,
    }
).sort_values(
    "Importance",
    ascending=False
)

importance_path = MODELS_DIR / "feature_importance.csv"

importance.to_csv(
    importance_path,
    index=False
)

print("\nFeature importance:")
print(importance.to_string(index=False))

print(f"\nFeature importance saved to: {importance_path}")


# ============================================================
# 14. COMPLETED
# ============================================================

print("\n" + "=" * 60)
print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated files:")
print(f"1. {model_path}")
print(f"2. {metrics_path}")
print(f"3. {comparison_path}")
print(f"4. {plot_path}")
print(f"5. {importance_path}")

print("\nNext step: integrate the saved model into your dashboard.")
