
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
BUILDING_FILE = BASE_DIR / "data" / "sample_building.json"


def load_building():
    """Load the sample building layout."""
    with BUILDING_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_room_energy(room):
    """Calculate estimated daily energy consumption for one room."""
    total_kwh = 0.0

    for appliance in room.get("appliances", []):
        total_kwh += (
            appliance["power_w"]
            * appliance["quantity"]
            * appliance["hours_per_day"]
            / 1000
        )

    return total_kwh


def get_floor_summary(floor):
    """Return a table of estimated energy consumption by room."""
    rows = []

    for room in floor["rooms"]:
        daily_kwh = calculate_room_energy(room)

        rows.append({
            "Room": room["name"],
            "Daily Energy (kWh)": round(daily_kwh, 2),
            "Monthly Energy (kWh)": round(daily_kwh * 30, 2),
        })

    return pd.DataFrame(rows)
