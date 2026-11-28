
import io
import math
import sqlite3
from pathlib import Path
from datetime import datetime, date

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Aircraft Fleet Fuel & Emission Analytics",
    page_icon="🛩️",
    layout="wide"
)

DB_PATH = "fleet_fuel_analytics.db"
MIN_RECORDS = 10

PHASES = [
    "Taxi",
    "Takeoff",
    "Climb",
    "Cruise",
    "Descent",
    "Landing"
]

AIRCRAFT_OPTIONS = [
    "A320", "A321", "A330", "A350",
    "B737", "B738", "B739", "B777",
    "B787", "ATR72", "E190", "Other"
]

# Generic fallback fuel flow, kg/hour
FALLBACK_FUEL_FLOW = {
    "A320": 2500,
    "A321": 2800,
    "A330": 5000,
    "A350": 5700,
    "B737": 2400,
    "B738": 2500,
    "B739": 2700,
    "B777": 7200,
    "B787": 5400,
    "ATR72": 700,
    "E190": 1700,
    "DEFAULT": 3000
}

# Generic screening emission factors, kg pollutant/kg fuel
EMISSION_FACTORS = {
    "CO2": 3.16,
    "NOx": 0.014,
    "SOx": 0.00084,
    "HC": 0.0003,
    "CO": 0.003
}


# ============================================================
# 2. DATABASE
# ============================================================

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    #conn.execute("PRAGMA journal_mode=WAL")
    return conn


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS flights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                flight_date TEXT,
                flight_number TEXT,
                aircraft_type TEXT,
                registration TEXT,
                origin TEXT,
                destination TEXT,
                route TEXT,
                distance_km REAL,
                flight_time_min REAL,
                payload_kg REAL,
                fuel_burn_kg REAL,
                fuel_rate_kg_km REAL,
                co2_kg REAL,
                nox_kg REAL,
                sox_kg REAL,
                hc_kg REAL,
                co_kg REAL,
                phase_fuel TEXT,
                fuel_method TEXT,
                profile TEXT,
                source TEXT,
                created_at TEXT
            )
        """)
        conn.commit()


def load_data():
    with get_connection() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM flights ORDER BY flight_date",
            conn
        )

    if not df.empty:
        df["flight_date"] = pd.to_datetime(
            df["flight_date"],
            errors="coerce"
        )

        import json

        def parse_json(value):
            try:
                return json.loads(value) if value else {}
            except Exception:
                return {}

        df["phase_fuel"] = df["phase_fuel"].apply(parse_json)

    return df


def save_record(record):
    import json

    record = record.copy()
    record["phase_fuel"] = json.dumps(record["phase_fuel"])

    columns = list(record.keys())
    placeholders = ", ".join(["?"] * len(columns))

    query = f"""
        INSERT INTO flights ({", ".join(columns)})
        VALUES ({placeholders})
    """

    with get_connection() as conn:
        conn.execute(
            query,
            tuple(record[col] for col in columns)
        )
        conn.commit()


def delete_all_records():
    with get_connection() as conn:
        conn.execute("DELETE FROM flights")
        conn.commit()


# ============================================================
# 3. FUEL AND EMISSION MODELS
# ============================================================

def safe_float(value, default=0.0):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def calculate_emissions(fuel):
    fuel = max(safe_float(fuel), 0)

    return {
        "co2_kg": fuel * EMISSION_FACTORS["CO2"],
        "nox_kg": fuel * EMISSION_FACTORS["NOx"],
        "sox_kg": fuel * EMISSION_FACTORS["SOx"],
        "hc_kg": fuel * EMISSION_FACTORS["HC"],
        "co_kg": fuel * EMISSION_FACTORS["CO"]
    }


def estimate_openap_fuel(aircraft, flight_time_min):
    try:
        from openap import FuelFlow

        model = FuelFlow(aircraft)

        fuel_flow = model.enroute(
            mass=65000,
            tas=230,
            alt=11000
        )

        fuel_flow = float(fuel_flow)

        if fuel_flow > 0 and math.isfinite(fuel_flow):
            fuel = fuel_flow * flight_time_min * 60 * 1.12
            return fuel, "OpenAP estimate"

    except Exception:
        pass

    return None, None


def estimate_fuel(aircraft, distance_km, flight_time_min):
    fuel, method = estimate_openap_fuel(
        aircraft,
        flight_time_min
    )

    if fuel is not None:
        return fuel, method

    aircraft = str(aircraft).upper()

    hourly_rate = FALLBACK_FUEL_FLOW.get(
        aircraft,
        FALLBACK_FUEL_FLOW["DEFAULT"]
    )

    hours = max(flight_time_min / 60, 0.01)

    distance_factor = min(
        max(distance_km / max(hours * 800, 1), 0.75),
        1.25
    )

    fuel = hourly_rate * hours * distance_factor * 1.12

    return fuel, "Fallback estimate"


def allocate_phase_fuel(total_fuel):
    shares = {
        "Taxi": 0.04,
        "Takeoff": 0.08,
        "Climb": 0.18,
        "Cruise": 0.55,
        "Descent": 0.11,
        "Landing": 0.04
    }

    return {
        phase: total_fuel * share
        for phase, share in shares.items()
    }


# ============================================================
# 4. SAMPLE DATA
# ============================================================

def load_sample_data():
    existing = load_data()

    if not existing.empty:
        return

    samples = [
        ("TG101", "A320", "HS-TXA", "BKK", "HKT", 675, 82, 14000),
        ("TG102", "A320", "HS-TXB", "HKT", "BKK", 675, 84, 14500),
        ("TG201", "B777", "HS-TJA", "BKK", "NRT", 4600, 330, 42000),
        ("TG202", "B777", "HS-TJB", "NRT", "BKK", 4600, 345, 41000),
        ("TG301", "B787", "HS-TWA", "BKK", "SIN", 1420, 150, 22000),
        ("TG302", "B787", "HS-TWB", "SIN", "BKK", 1420, 155, 22500),
        ("TG401", "A350", "HS-THA", "BKK", "CDG", 9440, 690, 48000),
        ("TG402", "A350", "HS-THB", "CDG", "BKK", 9440, 670, 47000),
        ("TG501", "B737", "HS-TDA", "BKK", "CNX", 584, 72, 12500),
        ("TG502", "B737", "HS-TDB", "CNX", "BKK", 584, 75, 13000),
        ("TG601", "A321", "HS-TCA", "BKK", "KUL", 1220, 135, 19000),
        ("TG602", "A321", "HS-TCB", "KUL", "BKK", 1220, 140, 19500)
    ]

    for i, item in enumerate(samples):
        fn, ac, reg, org, dest, dist, duration, payload = item

        fuel, method = estimate_fuel(ac, dist, duration)
        emissions = calculate_emissions(fuel)

        route = f"{org} → {dest}"

        record = {
            "flight_date": (
                date.today() - pd.Timedelta(days=(len(samples) - i) * 2)
            ).strftime("%Y-%m-%d"),
            "flight_number": fn,
            "aircraft_type": ac,
            "registration": reg,
            "origin": org,
            "destination": dest,
            "route": route,
            "distance_km": dist,
            "flight_time_min": duration,
            "payload_kg": payload,
            "fuel_burn_kg": fuel,
            "fuel_rate_kg_km": fuel / dist,
            **emissions,
            "phase_fuel": allocate_phase_fuel(fuel),
            "fuel_method": method,
            "profile": "Illustrative",
            "source": "sample",
            "created_at": datetime.now().isoformat()
        }

        save_record(record)


# ============================================================
# 5. INITIALIZE APPLICATION
# ============================================================

initialize_database()

st.title("🛩️ Aircraft Fleet Fuel & Emission Analytics")

st.caption(
    "Aircraft fuel consumption, emissions monitoring and fleet analytics"
)

# Sidebar
st.sidebar.header("Data Management")

if st.sidebar.button("Load Sample Dataset"):
    load_sample_data()
    st.sidebar.success("Sample data loaded.")
    st.rerun()

if st.sidebar.button("Delete All Records"):
    st.session_state["confirm_delete"] = True

if st.session_state.get("confirm_delete", False):
    st.sidebar.warning("Confirm permanent deletion?")

    if st.sidebar.button("Confirm Delete"):
        delete_all_records()
        st.session_state["confirm_delete"] = False
        st.rerun()

    if st.sidebar.button("Cancel"):
        st.session_state["confirm_delete"] = False
        st.rerun()


# ============================================================
# 6. FLIGHT INPUT FORM
# ============================================================

st.header("Add Flight Record")

with st.expander("Enter Flight Information", expanded=True):

    with st.form("flight_form"):

        c1, c2, c3 = st.columns(3)

        with c1:
            flight_date = st.date_input(
                "Flight Date",
                value=date.today()
            )

            flight_number = st.text_input(
                "Flight Number",
                placeholder="TG101"
            )

            aircraft_type = st.selectbox(
                "Aircraft Type",
                AIRCRAFT_OPTIONS
            )

            registration = st.text_input(
                "Aircraft Registration"
            )

        with c2:
            origin = st.text_input("Origin Airport")
            destination = st.text_input("Destination Airport")

            distance = st.number_input(
                "Distance (km)",
                min_value=1.0,
                value=675.0
            )

            flight_time = st.number_input(
                "Flight Time (minutes)",
                min_value=1.0,
                value=90.0
            )

        with c3:
            payload = st.number_input(
                "Payload (kg)",
                min_value=0.0,
                value=15000.0
            )

            manual_fuel = st.number_input(
                "Manual Fuel Burn (kg, 0 = estimate)",
                min_value=0.0,
                value=0.0
            )

            custom_aircraft = st.text_input(
                "Other Aircraft Type (optional)"
            )

        submit = st.form_submit_button(
            "Save Flight Record",
            use_container_width=True
        )

        if submit:

            if not flight_number.strip():
                st.error("Flight number is required.")

            elif not origin.strip() or not destination.strip():
                st.error("Origin and destination are required.")

            elif origin.strip().upper() == destination.strip().upper():
                st.error("Origin and destination must be different.")

            else:
                aircraft = aircraft_type

                if aircraft_type == "Other":
                    aircraft = custom_aircraft.strip() or "Other"

                if manual_fuel > 0:
                    fuel = manual_fuel
                    method = "Manual input"
                else:
                    fuel, method = estimate_fuel(
                        aircraft,
                        distance,
                        flight_time
                    )

                emissions = calculate_emissions(fuel)

                route = (
                    f"{origin.strip().upper()} → "
                    f"{destination.strip().upper()}"
                )

                record = {
                    "flight_date": flight_date.strftime("%Y-%m-%d"),
                    "flight_number": flight_number.strip().upper(),
                    "aircraft_type": aircraft.upper(),
                    "registration": registration.strip().upper(),
                    "origin": origin.strip().upper(),
                    "destination": destination.strip().upper(),
                    "route": route,
                    "distance_km": distance,
                    "flight_time_min": flight_time,
                    "payload_kg": payload,
                    "fuel_burn_kg": fuel,
                    "fuel_rate_kg_km": fuel / distance,
                    **emissions,
                    "phase_fuel": allocate_phase_fuel(fuel),
                    "fuel_method": method,
                    "profile": "User input",
                    "source": "user",
                    "created_at": datetime.now().isoformat()
                }

                save_record(record)

                st.success(
                    f"Saved successfully. Estimated fuel: {fuel:,.0f} kg"
                )

                st.rerun()


# ============================================================
# 7. LOAD AND FILTER DATA
# ============================================================

df_all = load_data()

st.divider()
st.header("Fleet Analytics Dashboard")

st.metric(
    "Total Stored Flight Records",
    f"{len(df_all):,}"
)

if len(df_all) < MIN_RECORDS:

    st.warning(
        f"Dashboard requires at least {MIN_RECORDS} records. "
        f"Current records: {len(df_all)}."
    )

    st.info(
        "Load sample data or add flight records to unlock analytics."
    )

else:

    # Sidebar filters
    st.sidebar.divider()
    st.sidebar.header("Dashboard Filters")

    min_date = df_all["flight_date"].min().date()
    max_date = df_all["flight_date"].max().date()

    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date)
    )

    aircraft_list = sorted(
        df_all["aircraft_type"].dropna().unique()
    )

    selected_aircraft = st.sidebar.multiselect(
        "Aircraft Type",
        aircraft_list,
        default=aircraft_list
    )

    route_list = sorted(
        df_all["route"].dropna().unique()
    )

    selected_routes = st.sidebar.multiselect(
        "Route",
        route_list,
        default=route_list
    )

    include_sample = st.sidebar.checkbox(
        "Include synthetic sample records",
        value=True
    )

    filtered = df_all.copy()

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range

        filtered = filtered[
            (filtered["flight_date"].dt.date >= start_date)
            & (filtered["flight_date"].dt.date <= end_date)
        ]

    filtered = filtered[
        filtered["aircraft_type"].isin(selected_aircraft)
    ]

    filtered = filtered[
        filtered["route"].isin(selected_routes)
    ]

    if not include_sample:
        filtered = filtered[
            filtered["source"] != "sample"
        ]

    if filtered.empty:

        st.warning("No records match the selected filters.")

    else:

        # ====================================================
        # 8. KPI
        # ====================================================

        total_fuel = filtered["fuel_burn_kg"].sum()
        total_co2 = filtered["co2_kg"].sum()
        total_nox = filtered["nox_kg"].sum()
        total_distance = filtered["distance_km"].sum()

        k1, k2, k3, k4, k5 = st.columns(5)

        k1.metric("Flights", f"{len(filtered):,}")
        k2.metric("Fuel Burn", f"{total_fuel:,.0f} kg")
        k3.metric("CO₂", f"{total_co2:,.0f} kg")
        k4.metric("NOₓ", f"{total_nox:,.1f} kg")
        k5.metric("Distance", f"{total_distance:,.0f} km")

        avg_fuel = filtered["fuel_burn_kg"].mean()

        avg_rate = filtered["fuel_rate_kg_km"].mean()

        st.caption(
            f"Average fuel per flight: {avg_fuel:,.0f} kg | "
            f"Average fuel intensity: {avg_rate:,.3f} kg/km"
        )

        # ====================================================
        # 9. FUEL TREND
        # ====================================================

        st.subheader("Fuel Consumption Trend")

        trend = (
            filtered.groupby("flight_date", as_index=False)
            .agg(
                fuel_burn_kg=("fuel_burn_kg", "sum"),
                co2_kg=("co2_kg", "sum")
            )
            .sort_values("flight_date")
        )

        fig_trend = px.line(
            trend,
            x="flight_date",
            y="fuel_burn_kg",
            markers=True,
            title="Daily Fuel Consumption",
            labels={
                "flight_date": "Date",
                "fuel_burn_kg": "Fuel (kg)"
            }
        )

        st.plotly_chart(
            fig_trend,
            use_container_width=True
        )

        # ====================================================
        # 10. AIRCRAFT COMPARISON
        # ====================================================

        st.subheader("Fuel Consumption by Aircraft")

        aircraft_summary = (
            filtered.groupby("aircraft_type", as_index=False)
            .agg(
                total_fuel=("fuel_burn_kg", "sum"),
                average_fuel=("fuel_burn_kg", "mean"),
                flights=("id", "count")
            )
            .sort_values("total_fuel", ascending=False)
        )

        fig_aircraft = px.bar(
            aircraft_summary,
            x="aircraft_type",
            y="total_fuel",
            color="aircraft_type",
            title="Total Fuel by Aircraft Type",
            labels={
                "aircraft_type": "Aircraft",
                "total_fuel": "Fuel (kg)"
            }
        )

        st.plotly_chart(
            fig_aircraft,
            use_container_width=True
        )

        # ====================================================
        # 11. EMISSION DONUT
        # ====================================================

        st.subheader("Emission Composition")

        emission_data = pd.DataFrame({
            "Pollutant": ["CO₂", "NOₓ", "SOₓ", "HC", "CO"],
            "Mass (kg)": [
                filtered["co2_kg"].sum(),
                filtered["nox_kg"].sum(),
                filtered["sox_kg"].sum(),
                filtered["hc_kg"].sum(),
                filtered["co_kg"].sum()
            ]
        })

        fig_donut = px.pie(
            emission_data,
            names="Pollutant",
            values="Mass (kg)",
            hole=0.55,
            title="Estimated Emissions"
        )

        st.plotly_chart(
            fig_donut,
            use_container_width=True
        )

        # ====================================================
        # 12. PARETO CHART
        # ====================================================

        st.subheader("Pareto: Fuel Burn by Route")

        pareto = (
            filtered.groupby("route", as_index=False)["fuel_burn_kg"]
            .sum()
            .sort_values("fuel_burn_kg", ascending=False)
        )

        if not pareto.empty and pareto["fuel_burn_kg"].sum() > 0:

            pareto["cumulative_pct"] = (
                100
                * pareto["fuel_burn_kg"].cumsum()
                / pareto["fuel_burn_kg"].sum()
            )

            figp = make_subplots(
                specs=[[{"secondary_y": True}]]
            )

            figp.add_trace(
                go.Bar(
                    x=pareto["route"],
                    y=pareto["fuel_burn_kg"],
                    name="Fuel (kg)"
                ),
                secondary_y=False
            )

            figp.add_trace(
                go.Scatter(
                    x=pareto["route"],
                    y=pareto["cumulative_pct"],
                    name="Cumulative %",
                    mode="lines+markers"
                ),
                secondary_y=True
            )

            figp.add_hline(
                y=80,
                line_dash="dash",
                line_color="red",
                annotation_text="80%",
                secondary_y=True
            )

            figp.update_layout(
                title="Route Fuel Pareto",
                xaxis_title="Route",
                hovermode="x unified"
            )

            figp.update_yaxes(
                title_text="Fuel (kg)",
                secondary_y=False
            )

            figp.update_yaxes(
                title_text="Cumulative (%)",
                range=[0, 105],
                secondary_y=True
            )

            st.plotly_chart(
                figp,
                use_container_width=True
            )

        else:
            st.info("No positive fuel data available for Pareto.")

        # ====================================================
        # 13. PIVOT TABLE
        # ====================================================

        st.subheader("Aircraft × Route Pivot / Heatmap")

        pivot = filtered.pivot_table(
            index="aircraft_type",
            columns="route",
            values="fuel_burn_kg",
            aggfunc="mean",
            fill_value=0
        )

        st.dataframe(
            pivot.style.format("{:,.0f}"),
            use_container_width=True
        )

        pivot_csv = pivot.to_csv().encode("utf-8-sig")

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            pivot.to_excel(
                writer,
                sheet_name="Fuel Pivot"
            )

            filtered.drop(
                columns=["phase_fuel"],
                errors="ignore"
            ).to_excel(
                writer,
                sheet_name="Flights",
                index=False
            )

        excel_buffer.seek(0)

        e1, e2 = st.columns(2)

        e1.download_button(
            "Export Pivot CSV",
            data=pivot_csv,
            file_name="aircraft_route_pivot.csv",
            mime="text/csv"
        )

        e2.download_button(
            "Export Analytics Excel",
            data=excel_buffer.getvalue(),
            file_name="fleet_analytics.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        # ====================================================
        # 14. PHASE FUEL ANALYSIS
        # ====================================================

        st.subheader("Estimated Fuel by Flight Phase")

        phase_totals = {
            phase: 0.0 for phase in PHASES
        }

        for phase_data in filtered["phase_fuel"]:

            if isinstance(phase_data, dict):

                for phase in PHASES:
                    phase_totals[phase] += safe_float(
                        phase_data.get(phase, 0)
                    )

        phase_df = pd.DataFrame({
            "Phase": list(phase_totals.keys()),
            "Fuel (kg)": list(phase_totals.values())
        })

        fig_phase = px.bar(
            phase_df,
            x="Phase",
            y="Fuel (kg)",
            color="Phase",
            title="Fuel Allocation by Flight Phase"
        )

        st.plotly_chart(
            fig_phase,
            use_container_width=True
        )

        # ====================================================
        # 15. EXECUTIVE SUMMARY
        # ====================================================

        st.divider()

        st.header("📝 Executive Summary & Operational Insights")

        type_mean = (
            filtered.groupby("aircraft_type")["fuel_rate_kg_km"]
            .mean()
            .dropna()
            .sort_values()
        )

        if len(type_mean) >= 2:

            best = type_mean.index[0]
            worst = type_mean.index[-1]

            if type_mean.iloc[0] > 0:

                diff_pct = (
                    type_mean.iloc[-1] / type_mean.iloc[0] - 1
                ) * 100

            else:
                diff_pct = np.nan

            st.write(
                f"Fuel per distance is lowest for **{best}** "
                f"and highest for **{worst}** in the filtered records."
            )

            if np.isfinite(diff_pct):
                st.write(
                    f"The difference is approximately **{diff_pct:.1f}%**."
                )

        elif len(type_mean) == 1:

            efficient_type = type_mean.index[0]

            st.write(
                f"Available aircraft type: **{efficient_type}**."
            )

        else:
            st.info("Insufficient fuel/km data for comparison.")

        all_phase_fuel = sum(phase_totals.values())

        if all_phase_fuel > 0:

            top_phase = max(
                phase_totals,
                key=phase_totals.get
            )

            share = (
                phase_totals[top_phase]
                / all_phase_fuel
                * 100
            )

            st.write(
                f"Estimated highest fuel phase: **{top_phase}** "
                f"({share:.1f}% of phase-allocated fuel)."
            )

        st.markdown("""
**Operational recommendations (hypotheses to validate, not dispatch instructions):**

- Review step-climb opportunities with flight planning, ATC constraints, winds, and aircraft performance data.
- Match aircraft capacity to route demand and stage length.
- Compare normalized kg/km and payload-adjusted metrics.
- Validate fuel estimates against actual uplift/FOB records and engine-specific data.
- Contrail assessment requires forecast temperature and ice-relative humidity.
""")

        st.caption(
            "Reliability note: results depend on user inputs, model version and simplified phase allocation. "
            "Synthetic flights must be excluded from operational reporting."
        )

        # ====================================================
        # 16. FLIGHT DATA TABLE
        # ====================================================

        st.subheader("Flight Records")

        display_columns = [
            "flight_date",
            "flight_number",
            "aircraft_type",
            "registration",
            "origin",
            "destination",
            "distance_km",
            "flight_time_min",
            "fuel_burn_kg",
            "co2_kg",
            "nox_kg",
            "fuel_method",
            "source"
        ]

        st.dataframe(
            filtered[display_columns],
            use_container_width=True,
            hide_index=True
        )

        csv_data = filtered.drop(
            columns=["phase_fuel"],
            errors="ignore"
        ).to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "Download All Flight Records CSV",
            data=csv_data,
            file_name="aircraft_flight_records.csv",
            mime="text/csv"
        )


# ============================================================
# 17. OPENAP MODEL ARCHITECTURE & REFERENCE
# ============================================================

st.divider()

with st.expander(
    "OpenAP Model Architecture & Reference",
    expanded=False
):

    st.markdown("""
This application is designed around OpenAP aircraft performance and
emissions concepts. Exact function signatures depend on the installed
OpenAP release.
""")

    st.subheader("OpenAP Core Models")

    core = pd.DataFrame([
        [
            "Aircraft & engines",
            "openap.prop",
            "Aircraft and engine metadata"
        ],
        [
            "Drag & thrust",
            "openap.Drag / openap.Thrust",
            "Aerodynamic drag and thrust"
        ],
        [
            "Kinematic models",
            "openap.WRAP",
            "Typical climb, cruise and descent profiles"
        ],
        [
            "Flight phase",
            "openap.FlightPhase",
            "Flight phase classification"
        ],
        [
            "Trajectory generation",
            "openap.FlightGenerator",
            "Trajectory generation"
        ],
        [
            "Fuel & emissions",
            "openap.FuelFlow / openap.Emission",
            "Fuel flow and emission calculations"
        ],
        [
            "Contrails",
            "openap.contrail",
            "Contrail modeling concepts"
        ]
    ], columns=[
        "Model",
        "API",
        "Purpose"
    ])

    st.dataframe(
        core,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("API Integration Status")

    api = pd.DataFrame([
        [
            "FuelFlow",
            "Attempted",
            "Enroute fuel-flow estimate; fallback if unavailable"
        ],
        [
            "prop",
            "Reference",
            "Aircraft metadata"
        ],
        [
            "WRAP",
            "Reference",
            "Aircraft performance profiles"
        ],
        [
            "FlightPhase",
            "Approximation",
            "Phase allocation is illustrative"
        ],
        [
            "Drag / Thrust",
            "Reference",
            "Not directly calculated in this prototype"
        ],
        [
            "Emission",
            "Generic factors",
            "Not direct engine-specific OpenAP emissions"
        ],
        [
            "FlightGenerator",
            "Reference",
            "Trajectory model not integrated"
        ],
        [
            "Contrail",
            "Not implemented",
            "Requires meteorological data"
        ]
    ], columns=[
        "Module",
        "Integration",
        "Notes"
    ])

    st.dataframe(
        api,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("References")

    st.markdown("""
- OpenAP documentation: https://openap.dev/
- OpenAP GitHub: https://github.com/junzis/openap
- Streamlit documentation: https://docs.streamlit.io/
- Plotly Python: https://plotly.com/python/
- SQLite documentation: https://www.sqlite.org/docs.html
""")

    st.warning("""
This is an analytics prototype. Fuel estimates, generic emission factors
and phase allocations are not certified operational calculations.

For operational or regulatory use, integrate a complete flight trajectory,
aircraft-specific engine data, weather inputs and validated emission models.
Do not use this prototype for dispatch, fuel planning or safety decisions.
""")


# ============================================================
# 18. FOOTER
# ============================================================

st.divider()

st.caption(
    "Aircraft Fleet Fuel & Emission Analytics | Streamlit + SQLite + OpenAP concept"
)

def update_record(record_id, flight_date, flight_number, aircraft_type, registration,
                  origin, destination, distance_km, flight_time_min, payload_kg, manual_fuel):
    # คำนวณ Fuel Burn และ Emissions ใหม่ด้วย OpenAP ทันทีที่แก้ไขข้อมูล
    fuel_burn, fuel_method = estimate_fuel(aircraft_type, distance_km, flight_time_min, payload_kg, manual_fuel)
    emissions = calculate_emissions(fuel_burn)
    phase_fuel = allocate_phase_fuel(fuel_burn)

    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        UPDATE flights
        SET flight_date = ?, flight_number = ?, aircraft_type = ?, registration = ?,
            origin = ?, destination = ?, distance_km = ?, flight_time_min = ?,
            payload_kg = ?, fuel_burn_kg = ?, fuel_method = ?,
            co2_kg = ?, nox_kg = ?, sox_kg = ?, hc_kg = ?, co_kg = ?, phase_fuel = ?
        WHERE id = ?
    ''', (
        str(flight_date), flight_number.strip().upper(), aircraft_type.strip().upper(),
        registration.strip().upper(), origin.strip().upper(), destination.strip().upper(),
        float(distance_km), float(flight_time_min), float(payload_kg),
        float(fuel_burn), fuel_method,
        emissions['CO2'], emissions['NOx'], emissions['SOx'], emissions['HC'], emissions['CO'],
        json.dumps(phase_fuel), int(record_id)
    ))
    conn.commit()
    conn.close()

def delete_record(record_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM flights WHERE id = ?", (int(record_id),))
    conn.commit()
    conn.close()

# ==========================================
# DATABASE UPDATE & DELETE FUNCTIONS
# ==========================================
def update_record(record_id, flight_date, flight_number, aircraft_type, registration,
                  origin, destination, distance_km, flight_time_min, payload_kg, manual_fuel):
    fuel_burn, fuel_method = estimate_fuel(aircraft_type, flight_time_min, manual_fuel)
    emissions = calculate_emissions(fuel_burn)
    phase_fuel = allocate_phase_fuel(fuel_burn)

    # รองรับทั้งคีย์แบบ 'co2_kg' (ตัวเล็ก) และ 'CO2' (ตัวใหญ่) ป้องกัน KeyError
    co2_val = emissions.get('co2_kg', emissions.get('CO2', fuel_burn * 3.16))
    nox_val = emissions.get('nox_kg', emissions.get('NOx', fuel_burn * 0.014))
    sox_val = emissions.get('sox_kg', emissions.get('SOx', fuel_burn * 0.00084))
    hc_val = emissions.get('hc_kg', emissions.get('HC', fuel_burn * 0.0005))
    co_val = emissions.get('co_kg', emissions.get('CO', fuel_burn * 0.003))

    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        UPDATE flights
        SET flight_date = ?, flight_number = ?, aircraft_type = ?, registration = ?,
            origin = ?, destination = ?, distance_km = ?, flight_time_min = ?,
            payload_kg = ?, fuel_burn_kg = ?, fuel_method = ?,
            co2_kg = ?, nox_kg = ?, sox_kg = ?, hc_kg = ?, co_kg = ?, phase_fuel = ?
        WHERE id = ?
    ''', (
        str(flight_date), flight_number.strip().upper(), aircraft_type.strip().upper(),
        registration.strip().upper(), origin.strip().upper(), destination.strip().upper(),
        float(distance_km), float(flight_time_min), float(payload_kg),
        float(fuel_burn), fuel_method,
        float(co2_val), float(nox_val), float(sox_val), float(hc_val), float(co_val),
        json.dumps(phase_fuel), int(record_id)
    ))
    conn.commit()
    conn.close()

def delete_record(record_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM flights WHERE id = ?", (int(record_id),))
    conn.commit()
    conn.close()

import json

# ==========================================
# DATABASE UPDATE & DELETE FUNCTIONS
# ==========================================
def update_record(record_id, flight_date, flight_number, aircraft_type, registration,
                  origin, destination, distance_km, flight_time_min, payload_kg, manual_fuel):
    fuel_burn, fuel_method = estimate_fuel(aircraft_type, flight_time_min, manual_fuel)
    emissions = calculate_emissions(fuel_burn)
    phase_fuel = allocate_phase_fuel(fuel_burn)

    # รองรับทั้งคีย์แบบ 'co2_kg' (ตัวเล็ก) และ 'CO2' (ตัวใหญ่) ป้องกัน KeyError
    co2_val = emissions.get('co2_kg', emissions.get('CO2', fuel_burn * 3.16))
    nox_val = emissions.get('nox_kg', emissions.get('NOx', fuel_burn * 0.014))
    sox_val = emissions.get('sox_kg', emissions.get('SOx', fuel_burn * 0.00084))
    hc_val = emissions.get('hc_kg', emissions.get('HC', fuel_burn * 0.0005))
    co_val = emissions.get('co_kg', emissions.get('CO', fuel_burn * 0.003))

    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        UPDATE flights
        SET flight_date = ?, flight_number = ?, aircraft_type = ?, registration = ?,
            origin = ?, destination = ?, distance_km = ?, flight_time_min = ?,
            payload_kg = ?, fuel_burn_kg = ?, fuel_method = ?,
            co2_kg = ?, nox_kg = ?, sox_kg = ?, hc_kg = ?, co_kg = ?, phase_fuel = ?
        WHERE id = ?
    ''', (
        str(flight_date), flight_number.strip().upper(), aircraft_type.strip().upper(),
        registration.strip().upper(), origin.strip().upper(), destination.strip().upper(),
        float(distance_km), float(flight_time_min), float(payload_kg),
        float(fuel_burn), fuel_method,
        float(co2_val), float(nox_val), float(sox_val), float(hc_val), float(co_val),
        json.dumps(phase_fuel), int(record_id)
    ))
    conn.commit()
    conn.close()

def delete_record(record_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM flights WHERE id = ?", (int(record_id),))
    conn.commit()
    conn.close()

import json

# ==========================================
# DATABASE UPDATE & DELETE FUNCTIONS
# ==========================================
def update_record(record_id, flight_date, flight_number, aircraft_type, registration,
                  origin, destination, distance_km, flight_time_min, payload_kg, manual_fuel):
    # ส่ง None แทน 0.0 เพื่อให้ estimate_fuel คำนวณผ่าน OpenAP อัตโนมัติ
    manual_val = float(manual_fuel) if float(manual_fuel) > 0 else None
    fuel_burn, fuel_method = estimate_fuel(aircraft_type, flight_time_min, manual_val)
    
    # ป้องกันกรณี estimate_fuel คืนค่า 0 หรือ None
    if not fuel_burn or fuel_burn <= 0:
        fuel_burn = float(flight_time_min) * 60.0 * 0.80
        fuel_method = "Fallback estimate"

    emissions = calculate_emissions(fuel_burn)
    phase_fuel = allocate_phase_fuel(fuel_burn)

    # รองรับทั้งคีย์แบบ 'co2_kg' (ตัวเล็ก) และ 'CO2' (ตัวใหญ่) ป้องกัน KeyError
    co2_val = emissions.get('co2_kg', emissions.get('CO2', fuel_burn * 3.16))
    nox_val = emissions.get('nox_kg', emissions.get('NOx', fuel_burn * 0.014))
    sox_val = emissions.get('sox_kg', emissions.get('SOx', fuel_burn * 0.00084))
    hc_val = emissions.get('hc_kg', emissions.get('HC', fuel_burn * 0.0005))
    co_val = emissions.get('co_kg', emissions.get('CO', fuel_burn * 0.003))

    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        UPDATE flights
        SET flight_date = ?, flight_number = ?, aircraft_type = ?, registration = ?,
            origin = ?, destination = ?, distance_km = ?, flight_time_min = ?,
            payload_kg = ?, fuel_burn_kg = ?, fuel_method = ?,
            co2_kg = ?, nox_kg = ?, sox_kg = ?, hc_kg = ?, co_kg = ?, phase_fuel = ?
        WHERE id = ?
    ''', (
        str(flight_date)[:10], flight_number.strip().upper(), aircraft_type.strip().upper(),
        registration.strip().upper(), origin.strip().upper(), destination.strip().upper(),
        float(distance_km), float(flight_time_min), float(payload_kg),
        float(fuel_burn), fuel_method,
        float(co2_val), float(nox_val), float(sox_val), float(hc_val), float(co_val),
        json.dumps(phase_fuel), int(record_id)
    ))
    conn.commit()
    conn.close()

def delete_record(record_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM flights WHERE id = ?", (int(record_id),))
    conn.commit()
    conn.close()

import json

# ==========================================
# DATABASE UPDATE & DELETE FUNCTIONS
# ==========================================
def update_record(record_id, flight_date, flight_number, aircraft_type, registration,
                  origin, destination, distance_km, flight_time_min, payload_kg, manual_fuel):
    # สลับลำดับให้ตรงกับต้นฉบับ: estimate_fuel(aircraft_type, manual_fuel, flight_time_min)
    fuel_burn, fuel_method = estimate_fuel(aircraft_type, float(manual_fuel), float(flight_time_min))
    
    # ป้องกันกรณี estimate_fuel คืนค่า 0 หรือ None
    if not fuel_burn or fuel_burn <= 0:
        fuel_burn = float(flight_time_min) * 60.0 * 0.80
        fuel_method = "Fallback estimate"

    emissions = calculate_emissions(fuel_burn)
    phase_fuel = allocate_phase_fuel(fuel_burn)

    # รองรับทั้งคีย์แบบ 'co2_kg' (ตัวเล็ก) และ 'CO2' (ตัวใหญ่) ป้องกัน KeyError
    co2_val = emissions.get('co2_kg', emissions.get('CO2', fuel_burn * 3.16))
    nox_val = emissions.get('nox_kg', emissions.get('NOx', fuel_burn * 0.014))
    sox_val = emissions.get('sox_kg', emissions.get('SOx', fuel_burn * 0.00084))
    hc_val = emissions.get('hc_kg', emissions.get('HC', fuel_burn * 0.0005))
    co_val = emissions.get('co_kg', emissions.get('CO', fuel_burn * 0.003))

    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        UPDATE flights
        SET flight_date = ?, flight_number = ?, aircraft_type = ?, registration = ?,
            origin = ?, destination = ?, distance_km = ?, flight_time_min = ?,
            payload_kg = ?, fuel_burn_kg = ?, fuel_method = ?,
            co2_kg = ?, nox_kg = ?, sox_kg = ?, hc_kg = ?, co_kg = ?, phase_fuel = ?
        WHERE id = ?
    ''', (
        str(flight_date)[:10], flight_number.strip().upper(), aircraft_type.strip().upper(),
        registration.strip().upper(), origin.strip().upper(), destination.strip().upper(),
        float(distance_km), float(flight_time_min), float(payload_kg),
        float(fuel_burn), fuel_method,
        float(co2_val), float(nox_val), float(sox_val), float(hc_val), float(co_val),
        json.dumps(phase_fuel), int(record_id)
    ))
    conn.commit()
    conn.close()

def delete_record(record_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM flights WHERE id = ?", (int(record_id),))
    conn.commit()
    conn.close()

# ==========================================
# EDIT / DELETE SINGLE RECORD UI
# ==========================================
with st.expander("แก้ไข หรือ ลบข้อมูลรายเที่ยวบิน (Edit / Delete Flight Record)", expanded=False):
    edit_df = load_data().sort_values('id', ascending=True).reset_index(drop=True)
    if not edit_df.empty:
        record_options = {
            f"รายการที่ {idx + 1} | {row['flight_number']} ({row['origin']} → {row['destination']}) - วันที่ {str(row['flight_date'])[:10]}": row['id']
            for idx, row in edit_df.iterrows()
        }
        selected_label = st.selectbox("เลือกเที่ยวบินที่ต้องการแก้ไขหรือลบ:", list(record_options.keys()))
        selected_id = record_options[selected_label]
        rec = edit_df[edit_df['id'] == selected_id].iloc[0]

        with st.form("edit_flight_form"):
            ec1, ec2, ec3 = st.columns(3)
            e_date = ec1.text_input("Flight Date (YYYY-MM-DD)", value=str(rec['flight_date'])[:10])
            e_flight_no = ec2.text_input("Flight Number", value=str(rec['flight_number']))
            e_ac_type = ec3.text_input("Aircraft Type", value=str(rec['aircraft_type']))

            ec4, ec5, ec6 = st.columns(3)
            e_reg = ec4.text_input("Aircraft Registration", value=str(rec['registration']))
            e_origin = ec5.text_input("Origin Airport", value=str(rec['origin']))
            e_dest = ec6.text_input("Destination Airport", value=str(rec['destination']))

            ec7, ec8, ec9, ec10 = st.columns(4)
            e_dist = ec7.number_input("Distance (km)", min_value=1.0, value=float(rec['distance_km']), step=10.0)
            e_time = ec8.number_input("Flight Time (min)", min_value=1.0, value=float(rec['flight_time_min']), step=1.0)
            e_payload = ec9.number_input("Payload (kg)", min_value=0.0, value=float(rec['payload_kg']), step=100.0)
            e_manual_fuel = ec10.number_input("Manual Fuel (0 = Auto)", min_value=0.0, value=0.0, step=100.0)

            btn_col1, btn_col2 = st.columns(2)
            save_edit = btn_col1.form_submit_button("💾 บันทึกการแก้ไข (Update & Recalculate)", use_container_width=True)
            delete_single = btn_col2.form_submit_button("🗑️ ลบเที่ยวบินนี้ (Delete Record)", use_container_width=True)

            if save_edit:
                if e_origin.strip().upper() == e_dest.strip().upper():
                    st.error("⚠️ สนามบินต้นทางและปลายทางต้องไม่ซ้ำกัน")
                else:
                    update_record(
                        selected_id, e_date, e_flight_no, e_ac_type, e_reg,
                        e_origin, e_dest, e_dist, e_time, e_payload, e_manual_fuel
                    )
                    st.success(f"✅ อัปเดตข้อมูลเที่ยวบิน {e_flight_no.upper()} ({e_origin.upper()} → {e_dest.upper()}) และคำนวณค่า OpenAP ใหม่เรียบร้อยแล้ว!")
                    st.rerun()

            if delete_single:
                delete_record(selected_id)
                st.warning(f"🗑️ ลบข้อมูลเที่ยวบิน {rec['flight_number']} ออกจากฐานข้อมูลแล้ว")
                st.rerun()

st.markdown("""
    <style>
    /* 1. ซ่อนแถบเครื่องมือขวาบนและเมนู */
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    .stAppDeployButton,
    #MainMenu,
    footer {
        display: none !important;
        visibility: hidden !important;
    }

    /* 2. ซ่อนไอคอน GitHub และป้าย Hosted with Streamlit มุมขวาล่าง (Viewer Badge) */
    [data-testid="stStatusWidget"],
    .viewerBadge_container__r5tak,
    .viewerBadge_link__qRIco,
    .styles_viewerBadge__CvC9N,
    a[href*="github.com"],
    a[href*="streamlit.io"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* 3. เปิดให้ปุ่มเปิด-ปิดแถบเมนูด้านข้าง (Sidebar) ทำงานได้ปกติบน iPhone */
    header[data-testid="stHeader"] {
        background: transparent !important;
        pointer-events: none !important;
    }
    button[kind="header"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="baseButton-headerNoPadding"] {
        pointer-events: auto !important;
        visibility: visible !important;
        display: flex !important;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# MOBILE-FRIENDLY DATA MANAGEMENT BAR
# ==========================================
with st.expander("⚙️ จัดการข้อมูล (Load Sample Dataset / Delete All Records)", expanded=False):
    dm_col1, dm_col2 = st.columns(2)
    with dm_col1:
        if st.button("📥 Load Sample Dataset", use_container_width=True):
            load_sample_data()
            st.success("✅ โหลดข้อมูลตัวอย่าง 12 เที่ยวบินสำเร็จ!")
            st.rerun()
    with dm_col2:
        if st.button("🗑️ Delete All Records", use_container_width=True):
            delete_all_records()
            st.warning("🗑️ ลบข้อมูลทั้งหมดออกจากฐานข้อมูลแล้ว")
            st.rerun()


