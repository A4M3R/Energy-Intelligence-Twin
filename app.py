from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Energy Consumption Predictor",
    page_icon="⚡",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "energy.csv"
MODEL_FILE = BASE_DIR / "models" / "best_energy_model.pkl"
METRICS_FILE = BASE_DIR / "models" / "model_metrics.csv"
IMPORTANCE_FILE = BASE_DIR / "models" / "feature_importance.csv"

st.title("⚡ Energy Consumption Predictor")
st.caption(
    "Machine learning • Energy forecasting • Electricity cost analysis"
)


# ============================================================
# 2. SIDEBAR: BUILDING PROFILE
# ============================================================

st.sidebar.header("🏢 Building Profile")

building_type = st.sidebar.selectbox(
    "Building type",
    [
        "Office",
        "Residential",
        "Educational Institution",
        "Hospital",
        "Retail Store",
        "Hotel",
        "Industrial Facility",
        "Other",
    ],
)

floor_area = st.sidebar.number_input(
    "Floor area (square metres)",
    min_value=1,
    max_value=1_000_000,
    value=1000,
    step=100,
)

tariff = st.sidebar.number_input(
    "Electricity tariff (₹ per kWh)",
    min_value=0.0,
    max_value=1000.0,
    value=8.0,
    step=0.5,
)

forecast_hours = st.sidebar.selectbox(
    "Forecast duration",
    options=[24, 48, 72],
    index=0,
    format_func=lambda hours: f"Next {hours} hours",
)

st.sidebar.divider()

st.sidebar.caption(
    "Building type and floor area are informational settings. "
    "They do not currently change the trained model's predictions."
)


# ============================================================
# 3. LOAD MODEL AND DATASET
# ============================================================

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


@st.cache_data
def load_dataset(data_path, modified_time):
    data = pd.read_csv(data_path)

    required_columns = ["timestamp", "building_1"]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
    )

    data["building_1"] = pd.to_numeric(
        data["building_1"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["timestamp", "building_1"]
    )

    data = data.sort_values("timestamp")

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last",
    )

    return data.reset_index(drop=True)


if not DATA_FILE.exists():
    st.error(f"Dataset not found: {DATA_FILE}")
    st.info("Check that data/energy.csv exists in your project.")
    st.stop()

if not MODEL_FILE.exists():
    st.error(f"Trained model not found: {MODEL_FILE}")
    st.info(
        "Run `python src/train_model.py` in your project terminal first."
    )
    st.stop()

try:
    model = load_model(str(MODEL_FILE))

    dataset = load_dataset(
        str(DATA_FILE),
        DATA_FILE.stat().st_mtime,
    )

except Exception as exc:
    st.error(f"Could not load the model or dataset: {exc}")
    st.stop()

if len(dataset) < 25:
    st.error(
        "At least 25 historical observations are required "
        "to generate a forecast."
    )
    st.stop()


# ============================================================
# 4. DATASET OVERVIEW
# ============================================================

latest_timestamp = dataset["timestamp"].iloc[-1]
earliest_timestamp = dataset["timestamp"].iloc[0]

st.divider()
st.header("📁 Dataset Overview")

info1, info2, info3 = st.columns(3)

info1.metric(
    "Historical Observations",
    f"{len(dataset):,}",
)

info2.metric(
    "First Observation",
    earliest_timestamp.strftime("%d %b %Y"),
)

info3.metric(
    "Latest Observation",
    latest_timestamp.strftime("%d %b %Y, %I:%M %p"),
)

if latest_timestamp < pd.Timestamp.now() - pd.Timedelta(days=7):
    st.warning(
        "Your dataset contains historical readings. The forecast begins "
        "after the last recorded timestamp; it is not a live measurement "
        "of current building consumption."
    )


# ============================================================
# 5. RECURSIVE FORECASTING
# ============================================================

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "previous_hour",
    "previous_2_hours",
    "previous_24_hours",
    "rolling_24h",
]


def generate_forecast(history, trained_model, number_of_hours):
    """Generate sequential forecasts using historical lag features."""

    values = history["building_1"].astype(float).tolist()
    last_timestamp = history["timestamp"].iloc[-1]

    forecast_timestamps = []
    forecast_values = []

    for step in range(1, number_of_hours + 1):
        future_timestamp = (
            last_timestamp + pd.Timedelta(hours=step)
        )

        previous_hour = values[-1]
        previous_2_hours = values[-2]
        previous_24_hours = values[-24]

        rolling_24h = float(np.mean(values[-24:]))

        hour = future_timestamp.hour
        day_of_week = future_timestamp.day_of_week
        month = future_timestamp.month
        is_weekend = int(day_of_week >= 5)

        features = pd.DataFrame(
            [{
                "hour": hour,
                "day_of_week": day_of_week,
                "month": month,
                "is_weekend": is_weekend,
                "previous_hour": previous_hour,
                "previous_2_hours": previous_2_hours,
                "previous_24_hours": previous_24_hours,
                "rolling_24h": rolling_24h,
            }],
            columns=FEATURE_COLUMNS,
        )

        prediction = float(trained_model.predict(features)[0])
        prediction = max(0.0, prediction)

        forecast_timestamps.append(future_timestamp)
        forecast_values.append(prediction)

        # Each prediction becomes part of the next input window.
        values.append(prediction)

    return pd.DataFrame({
        "timestamp": forecast_timestamps,
        "predicted_energy": forecast_values,
    })


try:
    forecast_df = generate_forecast(
        history=dataset,
        trained_model=model,
        number_of_hours=forecast_hours,
    )

except Exception as exc:
    st.error(f"Forecast generation failed: {exc}")
    st.info(
        "Check that the features in src/train_model.py match "
        "the features used by the forecasting function."
    )
    st.stop()


# ============================================================
# 6. ESTIMATED ENERGY AND COST
# ============================================================

forecast_df["estimated_cost"] = (
    forecast_df["predicted_energy"] * tariff
)

total_energy = forecast_df["predicted_energy"].sum()
total_cost = forecast_df["estimated_cost"].sum()
average_energy = forecast_df["predicted_energy"].mean()

peak_index = forecast_df["predicted_energy"].idxmax()

peak_energy = forecast_df.loc[
    peak_index, "predicted_energy"
]

peak_timestamp = forecast_df.loc[
    peak_index, "timestamp"
]


# ============================================================
# 7. BUILDING OVERVIEW
# ============================================================

st.divider()
st.header("🏢 Building Overview")

profile1, profile2, profile3 = st.columns(3)

profile1.metric("Building Type", building_type)
profile2.metric("Floor Area", f"{floor_area:,} m²")
profile3.metric("Electricity Tariff", f"₹{tariff:.2f}/kWh")

st.caption(
    "The building profile is informational and is not currently "
    "used as an input to the trained model."
)


# ============================================================
# 8. ENERGY SUMMARY
# ============================================================

st.divider()

st.header(f"📊 Energy Summary — Next {forecast_hours} Hours")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Predicted Energy",
    f"{total_energy:,.2f}",
)

col2.metric(
    "Estimated Electricity Cost",
    f"₹{total_cost:,.2f}",
)

col3.metric(
    "Average Hourly Consumption",
    f"{average_energy:,.2f}",
)

col4.metric(
    "Peak Hour Consumption",
    f"{peak_energy:,.2f}",
)

st.caption(
    f"Peak predicted consumption: "
    f"{peak_timestamp.strftime('%d %b %Y, %I:%M %p')}"
)


# ============================================================
# 9. ENERGY FORECAST CHART
# ============================================================

st.divider()
st.header("📈 Predicted Energy Consumption")

energy_chart = forecast_df.set_index("timestamp")[
    ["predicted_energy"]
]

st.line_chart(
    energy_chart,
    x_label="Forecast Time",
    y_label="Predicted Consumption (dataset units)",
)


# ============================================================
# 10. HOURLY COST CHART
# ============================================================

st.header("💰 Estimated Hourly Electricity Cost")

cost_chart = forecast_df.set_index("timestamp")[
    ["estimated_cost"]
]

st.bar_chart(
    cost_chart,
    x_label="Forecast Time",
    y_label="Estimated Cost (₹)",
)


# ============================================================
# 11. HOURLY FORECAST TABLE
# ============================================================

st.divider()
st.header("📋 Hourly Forecast Details")

display_df = forecast_df.rename(
    columns={
        "timestamp": "Forecast Time",
        "predicted_energy": "Predicted Energy",
        "estimated_cost": "Estimated Cost (₹)",
    }
).copy()

display_df["Forecast Time"] = (
    display_df["Forecast Time"].dt.strftime(
        "%d %b %Y, %I:%M %p"
    )
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# 12. DOWNLOAD FORECAST
# ============================================================

csv_data = forecast_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Forecast CSV",
    data=csv_data,
    file_name="energy_forecast.csv",
    mime="text/csv",
)


# ============================================================
# 13. MODEL EVALUATION
# ============================================================

st.divider()
st.header("🎯 Model Evaluation")

if METRICS_FILE.exists():
    try:
        metrics_df = pd.read_csv(METRICS_FILE)

        if not metrics_df.empty:
            metrics_row = metrics_df.iloc[0]

            metric1, metric2 = st.columns(2)

            if "Test_MAE" in metrics_df.columns:
                metric1.metric(
                    "Test MAE",
                    f"{float(metrics_row['Test_MAE']):.4f}",
                )

            if "Test_RMSE" in metrics_df.columns:
                metric2.metric(
                    "Test RMSE",
                    f"{float(metrics_row['Test_RMSE']):.4f}",
                )

            st.caption(
                "These metrics describe historical holdout-test performance. "
                "They do not guarantee the accuracy of a multi-step forecast."
            )
        else:
            st.info("The model metrics file is empty.")

    except Exception as exc:
        st.warning(f"Could not display model evaluation metrics: {exc}")
else:
    st.info(
        "No model_metrics.csv was found. Train the model to generate it."
    )


# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================

if IMPORTANCE_FILE.exists():
    st.divider()
    st.header("🔎 Model Feature Importance")

    try:
        importance_df = pd.read_csv(IMPORTANCE_FILE)

        if {"Feature", "Importance"}.issubset(importance_df.columns):
            importance_df = importance_df.sort_values(
                "Importance",
                ascending=False,
            )

            st.bar_chart(
                importance_df.set_index("Feature")[["Importance"]]
            )

            st.caption(
                "Feature importance describes how the trained model "
                "uses its inputs; it does not prove causation."
            )
        else:
            st.warning(
                "The feature importance file must contain "
                "'Feature' and 'Importance' columns."
            )

    except Exception as exc:
        st.warning(f"Could not display feature importance: {exc}")


# ============================================================
# 15. FORECAST METHODOLOGY
# ============================================================

with st.expander("ℹ️ Forecast methodology and limitations"):
    st.markdown(
        """
        **Model:** The model loaded from `models/best_energy_model.pkl`.

        **Forecasting method:** Recursive forecasting. Each predicted
        value is used when generating subsequent predictions.

        **Historical data:** The forecast starts after the last timestamp
        in the available dataset. It is not live meter monitoring.

        **Accuracy:** Historical test metrics do not directly measure
        the accuracy of the full recursive forecast.

        **Building profile:** Building type and floor area are informational
        settings and are not inputs to the current trained model.

        **Electricity costs:** Estimated cost is calculated by multiplying
        predicted consumption by the selected tariff. This assumes the
        model output represents kWh and excludes taxes, fixed charges,
        demand charges, and time-of-use pricing.

        **Digital Twin:** Room-level estimates are separate from the
        aggregate building forecast unless explicitly connected and
        validated against the same underlying data.
        """
    )


# ============================================================
# 16. ENERGY INTELLIGENCE DIGITAL TWIN
# ============================================================

st.divider()

st.header("🏢 Energy Intelligence / Digital Twin")

st.caption(
    "Explore room-level energy estimates in an interactive 3D building."
)

try:
    from src.digital_twin import render_digital_twin

    render_digital_twin()

except ImportError as exc:
    st.error(
        "The Digital Twin module could not be imported. "
        "Check that src/digital_twin.py exists and that the src "
        f"folder is a Python package. Details: {exc}"
    )

except Exception as exc:
    st.error(f"Could not render the Digital Twin: {exc}")


# ============================================================
# 17. FOOTER
# ============================================================

st.divider()

st.caption(
    "Energy Consumption Predictor | Machine-learning forecast "
    "based on the project's available historical data."
)
