import streamlit as st

from .building_model import calculate_room_energy, get_floor_summary


def render_building_explorer(building, tariff):
    """Render the 2D floor-plan and room-level energy explorer."""

    st.header("🏢 Building Digital Twin")
    st.write(
        "Explore the sample building, inspect rooms, "
        "and compare estimated electricity consumption."
    )

    floors = building["floors"]

    floor_names = [floor["name"] for floor in floors]

    selected_floor_name = st.selectbox(
        "Select a floor",
        floor_names,
        key="building_floor_selector",
    )

    selected_floor = next(
        floor for floor in floors
        if floor["name"] == selected_floor_name
    )

    st.subheader(f"🗺️ {selected_floor_name} — 2D Floor Plan")

    # Select a room to inspect.
    rooms = selected_floor["rooms"]

    room_names = [room["name"] for room in rooms]

    selected_room_name = st.selectbox(
        "Select a room to inspect",
        room_names,
        key="building_room_selector",
    )

    selected_room = next(
        room for room in rooms
        if room["name"] == selected_room_name
    )

    # Draw the room layout using Plotly.
    import plotly.graph_objects as go

    figure = go.Figure()

    max_x = max(
        room["x"] + room["width"] for room in rooms
    )

    max_y = max(
        room["y"] + room["height"] for room in rooms
    )

    for room in rooms:
        energy = calculate_room_energy(room)

        figure.add_shape(
            type="rect",
            x0=room["x"],
            y0=room["y"],
            x1=room["x"] + room["width"],
            y1=room["y"] + room["height"],
            fillcolor=(
                "#e74c3c"
                if energy >= 15
                else "#f39c12"
                if energy >= 5
                else "#2ecc71"
            ),
            opacity=0.55,
            line=dict(
                color=(
                    "#ffffff"
                    if room["name"] == selected_room_name
                    else "#34495e"
                ),
                width=4 if room["name"] == selected_room_name else 2,
            ),
        )

        figure.add_annotation(
            x=room["x"] + room["width"] / 2,
            y=room["y"] + room["height"] / 2,
            text=(
                f"{room['name']}<br>"
                f"{energy:.1f} kWh/day"
            ),
            showarrow=False,
            font=dict(color="#111111", size=11),
        )

    figure.update_layout(
        height=500,
        xaxis=dict(
            visible=False,
            range=[-0.5, max_x + 0.5],
            scaleanchor="y",
        ),
        yaxis=dict(
            visible=False,
            range=[max_y + 0.5, -0.5],
        ),
        margin=dict(l=10, r=10, t=10, b=10),
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="building_floor_plan",
    )

    st.caption(
        "Illustrative energy heatmap: red ≥ 15 kWh/day, "
        "orange ≥ 5 kWh/day, green < 5 kWh/day. "
        "Colors represent modeled estimates, not measured consumption."
    )

    # Room details
    st.subheader(f"🔌 {selected_room_name}")

    room_energy = calculate_room_energy(selected_room)

    metric1, metric2 = st.columns(2)

    metric1.metric(
        "Estimated Daily Energy",
        f"{room_energy:.2f} kWh",
    )

    metric2.metric(
        "Estimated Daily Cost",
        f"₹{room_energy * tariff:.2f}",
    )

    appliances = selected_room.get("appliances", [])

    if appliances:
        import pandas as pd

        appliance_table = pd.DataFrame(appliances)

        appliance_table["Daily Energy (kWh)"] = (
            appliance_table["power_w"]
            * appliance_table["quantity"]
            * appliance_table["hours_per_day"]
            / 1000
        )

        st.dataframe(
            appliance_table.rename(
                columns={
                    "name": "Appliance",
                    "power_w": "Power (W)",
                    "quantity": "Quantity",
                    "hours_per_day": "Hours/Day",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No appliances have been assigned to this room.")

    # Floor summary
    st.subheader("📊 Floor Energy Summary")

    summary = get_floor_summary(selected_floor)

    st.bar_chart(
        summary.set_index("Room")[["Daily Energy (kWh)"]]
    )

    st.dataframe(
        summary,
        width="stretch",
        hide_index=True,
    )
