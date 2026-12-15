import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


# ============================================================
# ENERGY INTELLIGENCE DIGITAL TWIN
# ============================================================

BG = "#0B1120"
PANEL = "#111B2E"
CYAN = "#35D9FF"
MUTED = "#9CB0C5"

DEFAULT_TARIFF = 8.0

# Illustrative room-level estimates.
# Replace these with measured data when it becomes available.
ROOMS = [
    {
        "name": "Reception",
        "floor": 1,
        "area": 35,
        "daily_kwh": 12.5,
        "equipment": {
            "Lighting": 2.0,
            "Computers": 4.0,
            "Air conditioning": 5.0,
            "Other equipment": 1.5,
        },
        "position": (0, 0),
    },
    {
        "name": "Office A",
        "floor": 1,
        "area": 45,
        "daily_kwh": 18.2,
        "equipment": {
            "Lighting": 2.2,
            "Computers": 7.0,
            "Air conditioning": 7.0,
            "Other equipment": 2.0,
        },
        "position": (1, 0),
    },
    {
        "name": "Office B",
        "floor": 1,
        "area": 40,
        "daily_kwh": 16.4,
        "equipment": {
            "Lighting": 2.0,
            "Computers": 6.4,
            "Air conditioning": 6.0,
            "Other equipment": 2.0,
        },
        "position": (2, 0),
    },
    {
        "name": "Meeting Room",
        "floor": 2,
        "area": 30,
        "daily_kwh": 8.7,
        "equipment": {
            "Lighting": 1.2,
            "Computers": 1.5,
            "Air conditioning": 4.5,
            "Other equipment": 1.5,
        },
        "position": (0, 1),
    },
    {
        "name": "Research Lab",
        "floor": 2,
        "area": 60,
        "daily_kwh": 28.5,
        "equipment": {
            "Lighting": 3.0,
            "Computers": 12.0,
            "Air conditioning": 8.0,
            "Other equipment": 5.5,
        },
        "position": (1, 1),
    },
    {
        "name": "Storage Room",
        "floor": 2,
        "area": 25,
        "daily_kwh": 4.2,
        "equipment": {
            "Lighting": 1.0,
            "Computers": 0.2,
            "Air conditioning": 1.0,
            "Other equipment": 2.0,
        },
        "position": (2, 1),
    },
    {
        "name": "Server Room",
        "floor": 3,
        "area": 35,
        "daily_kwh": 42.8,
        "equipment": {
            "Lighting": 1.0,
            "Computers": 28.0,
            "Air conditioning": 10.0,
            "Other equipment": 3.8,
        },
        "position": (0, 2),
    },
    {
        "name": "Conference Room",
        "floor": 3,
        "area": 55,
        "daily_kwh": 15.8,
        "equipment": {
            "Lighting": 2.0,
            "Computers": 3.0,
            "Air conditioning": 8.0,
            "Other equipment": 2.8,
        },
        "position": (1, 2),
    },
    {
        "name": "Cafeteria",
        "floor": 3,
        "area": 70,
        "daily_kwh": 22.8,
        "equipment": {
            "Lighting": 3.0,
            "Computers": 1.0,
            "Air conditioning": 6.0,
            "Other equipment": 12.8,
        },
        "position": (2, 2),
    },
]


# ============================================================
# HELPERS
# ============================================================

def energy_status(kwh):
    """Categorize estimated daily room consumption."""

    if kwh < 5:
        return "Low", "#22C55E"

    if kwh < 10:
        return "Moderate", "#EAB308"

    if kwh < 20:
        return "High", "#F97316"

    return "Critical", "#F43F5E"


def build_room_dataframe(tariff):
    """Create the room register and calculate estimated costs."""

    rows = []

    for room in ROOMS:
        daily = room["daily_kwh"]
        monthly = daily * 30

        rows.append({
            "Floor": room["floor"],
            "Room": room["name"],
            "Area (m²)": room["area"],
            "Daily Energy (kWh)": daily,
            "Monthly Energy (kWh)": monthly,
            "Estimated Daily Cost (₹)": daily * tariff,
            "Estimated Monthly Cost (₹)": monthly * tariff,
            "Energy Status": energy_status(daily)[0],
            "Equipment": ", ".join(room["equipment"].keys()),
        })

    return pd.DataFrame(rows)


def create_cube(x, y, z, width, depth, height, color, name):
    """Create a room-shaped 3D cuboid."""

    vertices = [
        (x, y, z),
        (x + width, y, z),
        (x + width, y + depth, z),
        (x, y + depth, z),
        (x, y, z + height),
        (x + width, y, z + height),
        (x + width, y + depth, z + height),
        (x, y + depth, z + height),
    ]

    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]

    # Two triangles per cuboid face.
    i = [
        0, 0, 4, 4, 0, 0,
        1, 1, 2, 2, 3, 3,
    ]

    j = [
        1, 2, 5, 6, 1, 5,
        2, 6, 3, 7, 0, 4,
    ]

    k = [
        2, 3, 6, 7, 5, 4,
        6, 5, 7, 6, 4, 7,
    ]

    return go.Mesh3d(
        x=xs,
        y=ys,
        z=zs,
        i=i,
        j=j,
        k=k,
        color=color,
        opacity=0.82,
        flatshading=True,
        name=name,
        hoverinfo="skip",
        showscale=False,
        lighting={
            "ambient": 0.65,
            "diffuse": 0.8,
            "specular": 0.25,
            "roughness": 0.65,
        },
    )


# ============================================================
# 3D BUILDING VIEW
# ============================================================

def create_building_figure(selected_floor, label_mode, selected_room):
    fig = go.Figure()

    room_x = []
    room_y = []
    room_z = []
    room_labels = []
    room_customdata = []
    room_colors = []
    room_sizes = []

    # Three floors, three rooms per floor.
    for room in ROOMS:
        floor = room["floor"]
        col, row = room["position"]

        x = col * 3.2
        y = row * 3.2
        z = (floor - 1) * 3.0

        daily = room["daily_kwh"]
        status, color = energy_status(daily)

        if label_mode == "Cost":
            label_value = f"₹{daily * DEFAULT_TARIFF:,.0f}/day"
        else:
            label_value = f"{daily:.1f} kWh/day"

        # Fade rooms on other floors.
        visible_floor = floor == selected_floor

        cube_color = color if visible_floor else "#536174"

        if room["name"] == selected_room:
            cube_color = CYAN

        fig.add_trace(
            create_cube(
                x=x,
                y=y,
                z=z,
                width=2.5,
                depth=2.3,
                height=1.65,
                color=cube_color,
                name=room["name"],
            )
        )

        # Invisible-ish interaction points above each room.
        # Selecting these points selects the corresponding room.
        room_x.append(x + 1.25)
        room_y.append(y + 1.15)
        room_z.append(z + 1.95)

        room_labels.append(
            f"{room['name']}<br>{label_value}"
        )

        room_customdata.append([
            room["name"],
            floor,
            daily,
            daily * 30,
            daily * DEFAULT_TARIFF,
            daily * 30 * DEFAULT_TARIFF,
            status,
        ])

        room_colors.append(
            CYAN if room["name"] == selected_room
            else color if visible_floor
            else "#536174"
        )

        room_sizes.append(
            12 if room["name"] == selected_room else 8
        )

    fig.add_trace(
        go.Scatter3d(
            x=room_x,
            y=room_y,
            z=room_z,
            mode="markers+text",
            text=room_labels,
            textposition="top center",
            textfont=dict(
                color="#F1F7FF",
                size=10,
            ),
            marker=dict(
                size=room_sizes,
                color=room_colors,
                opacity=0.95,
                line=dict(
                    color="#FFFFFF",
                    width=1,
                ),
            ),
            customdata=room_customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Floor: %{customdata[1]}<br>"
                "Daily energy: %{customdata[2]:.1f} kWh<br>"
                "Monthly energy: %{customdata[3]:.1f} kWh<br>"
                "Daily cost: ₹%{customdata[4]:.2f}<br>"
                "Monthly cost: ₹%{customdata[5]:.2f}<br>"
                "Status: %{customdata[6]}"
                "<extra></extra>"
            ),
            name="Room selection",
        )
    )

    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(
            color="#F1F7FF",
            family="Arial",
        ),
        scene=dict(
            bgcolor=BG,
            xaxis=dict(
                visible=False,
                range=[-0.5, 8.5],
            ),
            yaxis=dict(
                visible=False,
                range=[-0.5, 8.5],
            ),
            zaxis=dict(
                visible=False,
                range=[-0.5, 9.0],
            ),
            aspectmode="manual",
            aspectratio=dict(
                x=1.15,
                y=1.05,
                z=1.0,
            ),
            camera=dict(
                eye=dict(
                    x=1.65,
                    y=1.65,
                    z=1.35,
                )
            ),
        ),
        showlegend=False,
    )

    return fig


# ============================================================
# MAIN DASHBOARD
# ============================================================

def render_digital_twin(tariff=DEFAULT_TARIFF, ml_forecast=None):
    """
    Render the interactive building energy dashboard.

    tariff:
        Electricity cost per kWh in rupees.

    ml_forecast:
        Optional building-wide forecast, in kWh/day.
        This is kept separate from illustrative room estimates.
    """

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(120deg, #111B2A, #173A66);
            padding: 25px;
            border-radius: 18px;
            border: 1px solid #35D9FF;
            margin-bottom: 18px;
        ">
            <div style="
                color: #35D9FF;
                font-size: 12px;
                font-weight: 800;
                letter-spacing: 3px;
            ">
                ENERGY INTELLIGENCE / DIGITAL TWIN
            </div>
            <h1 style="
                margin: 8px 0;
                color: #F1F7FF;
                font-size: 32px;
            ">
                Building Operations Console
            </h1>
            <p style="
                margin: 0;
                color: #B7C7DA;
                font-size: 15px;
            ">
                Interactive 3D building · Room energy register ·
                Equipment estimates · Cost analysis
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Keep the room data independent of the ML forecast.
    room_df = build_room_dataframe(tariff)

    total_daily = sum(room["daily_kwh"] for room in ROOMS)
    total_monthly = total_daily * 30
    daily_cost = total_daily * tariff
    monthly_cost = total_monthly * tariff

    highest_room = max(
        ROOMS,
        key=lambda room: room["daily_kwh"],
    )

    st.caption(
        "Room-level values are illustrative estimates. "
        "They are not measured readings."
    )

    if ml_forecast is not None:
        st.info(
            f"Building-wide ML forecast supplied: "
            f"{float(ml_forecast):,.2f} kWh/day. "
            "This is displayed separately from the illustrative "
            "room-level estimates."
        )

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Building floors",
            "3",
        )

    with c2:
        st.metric(
            "Monitored rooms",
            len(ROOMS),
        )

    with c3:
        st.metric(
            "Estimated daily energy",
            f"{total_daily:,.1f} kWh",
        )

    with c4:
        st.metric(
            "Highest-use room",
            highest_room["name"],
            f"{highest_room['daily_kwh']:.1f} kWh/day",
        )

    st.divider()

    # --------------------------------------------------------
    # 3D VIEW CONTROLS
    # --------------------------------------------------------

    st.subheader("🏗️ 3D Building View")

    controls1, controls2, controls3 = st.columns([1, 1, 1])

    with controls1:
        selected_floor = st.selectbox(
            "Focus on floor",
            options=[1, 2, 3],
            format_func=lambda x: f"Floor {x}",
            key="digital_twin_floor",
        )

    with controls2:
        label_mode = st.radio(
            "Room labels",
            ["Energy", "Cost"],
            horizontal=True,
            key="digital_twin_label_mode",
        )

    with controls3:
        selected_room = st.selectbox(
            "Inspect a room",
            options=[room["name"] for room in ROOMS],
            key="digital_twin_selected_room",
        )

    st.caption(
        "Click a room marker to inspect it. Drag to rotate the building "
        "and scroll to zoom. Use the room selector if clicking a marker "
        "is difficult."
    )

    fig = create_building_figure(
        selected_floor=selected_floor,
        label_mode=label_mode,
        selected_room=selected_room,
    )

    try:
        plot_event = st.plotly_chart(
            fig,
            use_container_width=True,
            key="digital_twin_3d",
            on_select="rerun",
            selection_mode="points",
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "responsive": True,
            },
        )

        # Read the selected room from Plotly's point selection.
        if plot_event and hasattr(plot_event, "selection"):
            points = plot_event.selection.get("points", [])

            if points:
                customdata = points[0].get("customdata")

                if customdata and customdata[0] in [
                    room["name"] for room in ROOMS
                ]:
                    if customdata[0] != selected_room:
                        st.session_state[
                            "digital_twin_selected_room"
                        ] = customdata[0]
                        st.rerun()

    except TypeError:
        # Older Streamlit versions may not support on_select.
        st.plotly_chart(
            fig,
            use_container_width=True,
            key="digital_twin_3d_fallback",
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "responsive": True,
            },
        )

    st.markdown(
        """
        **Energy intensity legend**

        🟢 Low: under 5 kWh/day &nbsp;&nbsp;
        🟡 Moderate: 5–10 kWh/day &nbsp;&nbsp;
        🟠 High: 10–20 kWh/day &nbsp;&nbsp;
        🔴 Critical: 20+ kWh/day
        """
    )

    st.divider()

    # --------------------------------------------------------
    # SELECTED ROOM DETAILS
    # --------------------------------------------------------

    room = next(
        r for r in ROOMS
        if r["name"] == selected_room
    )

    room_daily = room["daily_kwh"]
    room_monthly = room_daily * 30
    room_daily_cost = room_daily * tariff
    room_monthly_cost = room_monthly * tariff

    st.subheader(f"🔎 Room Inspector — {room['name']}")

    r1, r2, r3, r4 = st.columns(4)

    with r1:
        st.metric(
            "Floor",
            room["floor"],
        )

    with r2:
        st.metric(
            "Area",
            f"{room['area']} m²",
        )

    with r3:
        st.metric(
            "Estimated daily energy",
            f"{room_daily:.1f} kWh",
        )

    with r4:
        st.metric(
            "Estimated daily cost",
            f"₹{room_daily_cost:,.2f}",
        )

    st.write(
        f"**Energy status:** {energy_status(room_daily)[0]} "
        f"· **Monthly energy:** {room_monthly:.1f} kWh "
        f"· **Monthly cost:** ₹{room_monthly_cost:,.2f}"
    )

    appliance_df = pd.DataFrame(
        [
            {
                "Equipment": equipment,
                "Estimated Daily Energy (kWh)": energy,
                "Estimated Monthly Energy (kWh)": energy * 30,
                "Estimated Daily Cost (₹)": energy * tariff,
                "Estimated Monthly Cost (₹)": energy * 30 * tariff,
            }
            for equipment, energy in room["equipment"].items()
        ]
    )

    st.markdown("#### Equipment energy breakdown")

    appliance_col, appliance_chart_col = st.columns([1, 1])

    with appliance_col:
        st.dataframe(
            appliance_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Estimated Daily Energy (kWh)": st.column_config.NumberColumn(
                    format="%.2f"
                ),
                "Estimated Monthly Energy (kWh)": st.column_config.NumberColumn(
                    format="%.2f"
                ),
                "Estimated Daily Cost (₹)": st.column_config.NumberColumn(
                    format="₹%.2f"
                ),
                "Estimated Monthly Cost (₹)": st.column_config.NumberColumn(
                    format="₹%.2f"
                ),
            },
        )

    with appliance_chart_col:
        appliance_fig = px.pie(
            appliance_df,
            values="Estimated Daily Energy (kWh)",
            names="Equipment",
            hole=0.55,
            title="Daily energy share",
            color_discrete_sequence=[
                "#35D9FF",
                "#8B5CF6",
                "#F97316",
                "#22C55E",
            ],
        )

        appliance_fig.update_layout(
            paper_bgcolor=BG,
            plot_bgcolor=BG,
            font_color="#F1F7FF",
            legend_title_text="Equipment",
            margin=dict(l=10, r=10, t=50, b=10),
        )

        st.plotly_chart(
            appliance_fig,
            use_container_width=True,
            key="digital_twin_appliance_pie",
        )

    st.divider()

    # --------------------------------------------------------
    # ROOM ENERGY REGISTER
    # --------------------------------------------------------

    st.subheader("📋 Room Energy Register")

    search = st.text_input(
        "Search rooms or equipment",
        placeholder="e.g. Server Room, Computers, Air conditioning",
        key="digital_twin_room_search",
    )

    register = room_df.copy()

    if search.strip():
        mask = (
            register["Room"].str.contains(
                search,
                case=False,
                na=False,
            )
            | register["Equipment"].str.contains(
                search,
                case=False,
                na=False,
            )
        )

        register = register[mask]

    st.dataframe(
        register.drop(columns=["Equipment"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Daily Energy (kWh)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Monthly Energy (kWh)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Estimated Daily Cost (₹)": st.column_config.NumberColumn(
                format="₹%.2f"
            ),
            "Estimated Monthly Cost (₹)": st.column_config.NumberColumn(
                format="₹%.2f"
            ),
        },
    )

    st.divider()

    # --------------------------------------------------------
    # ENERGY COMPARISON
    # --------------------------------------------------------

    st.subheader("📊 Room Energy Comparison")

    chart_mode = st.radio(
        "Compare by",
        ["Daily energy", "Monthly energy", "Daily cost", "Monthly cost"],
        horizontal=True,
        key="digital_twin_comparison_mode",
    )

    metric_map = {
        "Daily energy": (
            "Daily Energy (kWh)",
            "Estimated daily energy (kWh)",
        ),
        "Monthly energy": (
            "Monthly Energy (kWh)",
            "Estimated monthly energy (kWh)",
        ),
        "Daily cost": (
            "Estimated Daily Cost (₹)",
            "Estimated daily cost (₹)",
        ),
        "Monthly cost": (
            "Estimated Monthly Cost (₹)",
            "Estimated monthly cost (₹)",
        ),
    }

    column_name, axis_title = metric_map[chart_mode]

    chart_df = room_df.sort_values(
        column_name,
        ascending=True,
    )

    bar_fig = px.bar(
        chart_df,
        x=column_name,
        y="Room",
        orientation="h",
        color=column_name,
        color_continuous_scale=[
            "#22C55E",
            "#EAB308",
            "#F97316",
            "#F43F5E",
        ],
        title=chart_mode,
    )

    bar_fig.update_layout(
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font_color="#F1F7FF",
        xaxis_title=axis_title,
        yaxis_title="Room",
        coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=55, b=10),
    )

    st.plotly_chart(
        bar_fig,
        use_container_width=True,
        key="digital_twin_energy_comparison",
    )

    # --------------------------------------------------------
    # BUILDING SUMMARY
    # --------------------------------------------------------

    st.subheader("🏢 Building Energy Summary")

    summary1, summary2, summary3 = st.columns(3)

    with summary1:
        st.metric(
            "Estimated monthly consumption",
            f"{total_monthly:,.1f} kWh",
        )

    with summary2:
        st.metric(
            "Estimated monthly electricity cost",
            f"₹{monthly_cost:,.2f}",
        )

    with summary3:
        st.metric(
            "Electricity tariff",
            f"₹{tariff:.2f}/kWh",
        )

    st.caption(
        "Monthly values assume 30 days of similar usage. "
        "Equipment estimates are illustrative and may not exactly "
        "match building-wide ML forecasts."
    )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    st.subheader("📥 Export Your Analysis")

    export_df = room_df.drop(columns=["Equipment"])

    csv = export_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Room Energy Register (CSV)",
        data=csv,
        file_name="room_energy_register.csv",
        mime="text/csv",
        key="digital_twin_export",
    )