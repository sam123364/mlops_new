"""Urban Rainwater Harvesting Estimation & Decision Support System (Bengaluru).

MLOps Course Project - RV College of Engineering
Phase 3: Productionization, Governance, and Deployment Interface.
"""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request
import urllib.error

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Page setup with professional engineering style
st.set_page_config(
    page_title="Bengaluru RWH Decision Support System",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT_DIR / "reports"
CONFIG_DIR = ROOT_DIR / "config"

# Custom CSS for clean, non-AI corporate UI styling
st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3, h4 {
        color: #1e293b;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-weight: 600;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-label {
        font-size: 13px;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-sub {
        font-size: 12px;
        color: #475569;
        margin-top: 4px;
    }
    .status-badge-mandatory {
        background-color: #fef2f2;
        border: 1px solid #f87171;
        color: #991b1b;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 14px;
        font-weight: 500;
    }
    .status-badge-optional {
        background-color: #f0fdf4;
        border: 1px solid #4ade80;
        color: #166534;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 14px;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar System Architecture
st.sidebar.markdown("### Bengaluru RWH System")
st.sidebar.caption("Municipal Water Harvesting & Decision Support Engine")
st.sidebar.markdown(
    """
**Active Model:** B2 Empirical Quantiles  
**Registry Stage:** Production (v1)  
**Resolution:** IMD 0.25° Grid (~27 km)  
**Metadata:** [DAGsHub MLflow Registry](https://dagshub.com/sam123364/mlops_new)
"""
)
st.sidebar.divider()

api_status_container = st.sidebar.container()
API_URL = "http://localhost:8000"


def check_api_health() -> tuple[bool, dict]:
    try:
        req = urllib.request.Request(f"{API_URL}/health", headers={"User-Agent": "Streamlit"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status == 200:
                return True, json.loads(resp.read().decode())
    except Exception:
        pass
    return False, {}


api_live, health_data = check_api_health()
if api_live:
    api_status_container.success("Inference Service: ONLINE (FastAPI :8000)")
else:
    api_status_container.info("Inference Service: STANDALONE (Local Climatology)")

# Primary Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Hydrological Estimation & Sizing",
        "2. Model Leaderboard & Evaluation",
        "3. Pipeline Architecture & Governance",
        "4. Drift Telemetry & Reliability",
    ]
)

# ==============================================================================
# TAB 1: HYDROLOGICAL ESTIMATION & CITIZEN SIZING
# ==============================================================================
with tab1:
    st.subheader("Rooftop Catchment Yield & Tank Sizing Analysis")
    st.caption("Location-specific probabilistic rainfall analysis, storage optimization, and BWSSB bylaw compliance.")

    col1, col2 = st.columns([1, 2], gap="medium")

    with col1:
        st.markdown("##### 1. Location & Temporal Range")

        preset = st.selectbox(
            "Service Zone / Landmark",
            [
                "Custom Coordinates",
                "Jayanagar (12.93°N, 77.58°E)",
                "Whitefield (12.97°N, 77.75°E)",
                "Electronic City (12.84°N, 77.66°E)",
                "Indiranagar (12.97°N, 77.64°E)",
                "Yelahanka (13.10°N, 77.59°E)",
            ],
        )

        if "Jayanagar" in preset:
            def_lat, def_lon = 12.93, 77.58
        elif "Whitefield" in preset:
            def_lat, def_lon = 12.97, 77.75
        elif "Electronic City" in preset:
            def_lat, def_lon = 12.84, 77.66
        elif "Indiranagar" in preset:
            def_lat, def_lon = 12.97, 77.64
        elif "Yelahanka" in preset:
            def_lat, def_lon = 13.10, 77.59
        else:
            def_lat, def_lon = 12.97, 77.59

        c_lat, c_lon = st.columns(2)
        with c_lat:
            lat = st.number_input("Latitude (°N)", value=def_lat, min_value=12.5, max_value=13.5, step=0.01)
        with c_lon:
            lon = st.number_input("Longitude (°E)", value=def_lon, min_value=77.0, max_value=78.0, step=0.01)

        c_yr, c_mo = st.columns([1, 2])
        with c_yr:
            year = st.number_input("Year", value=2026, min_value=1970, max_value=2030, step=1)
        with c_mo:
            month_names = {
                1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
                5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
                9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"
            }
            month = st.select_slider("Calendar Month", options=list(range(1, 13)), value=9, format_func=lambda m: f"{m} ({month_names[m]})")

        st.markdown("##### 2. Physical Site Parameters")
        roof_type = st.selectbox(
            "Catchment Surface",
            ["Concrete / Flat Terrace (C = 0.85)", "Sloped Metal Sheeting (C = 0.90)", "Asphalt / Composite Tile (C = 0.80)"],
            help="Runoff coefficient per CPWD Rainwater Harvesting Guidelines."
        )
        c_default = 0.85 if "Concrete" in roof_type else (0.90 if "Metal" in roof_type else 0.80)

        c_rf, c_pl = st.columns(2)
        with c_rf:
            roof_area = st.number_input(
                "Roof Area (m²)",
                value=120.0,
                min_value=10.0,
                max_value=10000.0,
                step=10.0,
                help="Catchment area of your rooftop that collects rainwater.",
            )
        with c_pl:
            plot_area = st.number_input(
                "Plot Area (m²)",
                value=150.0,
                min_value=10.0,
                max_value=20000.0,
                step=10.0,
                help="Total land/site area; used to check BWSSB mandatory RWH rules (>= 108 m²).",
            )

        num_floors = st.number_input(
            "Total Floors (G + N)",
            value=2,
            min_value=1,
            max_value=25,
            step=1,
            help="Used to compute built-up area (Roof Area × Floors) for BWSSB compliance (>= 216 m²).",
        )
        built_up_area = roof_area * num_floors

        paved_ground = max(0.0, plot_area - roof_area)
        if roof_area > plot_area:
            st.warning("Physical Constraint: Roof Area cannot exceed Plot Area. Please adjust your inputs.")
        has_paved_driveway = st.checkbox(f"Paved Ground / Driveway Present ({paved_ground:.0f} m²)", value=(paved_ground > 15.0))

        space_option = st.selectbox(
            "Storage Constraints",
            [
                "Ample Ground Area (Underground Sump + Pit)",
                "Restricted Space (Overhead / Sintax Plastic Tanks)",
                "Borewell Injection (Direct Groundwater Recharge)"
            ]
        )

        st.markdown("##### 3. Demand & Quality Thresholds")
        c_occ, c_dem = st.columns([1, 2])
        with c_occ:
            occupants = st.number_input("Occupancy", value=4, min_value=1, max_value=50, step=1)
        with c_dem:
            water_use_mode = st.radio("Per Capita Standard", ["Total (135 LPCD - BIS 1172)", "Non-Potable (45 LPCD - CPHEEO)"])
        per_capita_lpcd = 135 if "135" in water_use_mode else 45

        c_runoff = st.slider("Calibrated Runoff Coefficient (C)", min_value=0.60, max_value=0.95, value=c_default)
        first_flush = st.number_input("First-Flush Diversion (mm)", value=1.5, min_value=0.0, max_value=5.0, step=0.5)

        if first_flush < 1.0:
            st.caption("Notice: First-flush diversion under 1.0 mm increases particulate sediment in storage.")

        run_btn = st.button("Compute Sizing & Compliance", type="primary")

    with col2:
        if not run_btn and "last_prediction" not in st.session_state:
            st.info("Configure site parameters on the left and select **Compute Sizing & Compliance** to run the hydrological analysis.")
            st.markdown(
                """
                **Scope of Analysis:**
                1. **Probabilistic Catchment Yield:** Normal ($Q_{50}$), Dry ($Q_{10}$), and Surplus ($Q_{90}$) scenarios.
                2. **Water Balance & Demand Offset:** Assessment against BIS 1172 domestic benchmarks.
                3. **Diminishing Returns Sizing:** Optimal storage capacity determination.
                4. **Regulatory Audit:** Threshold evaluation under the BWSSB Act.
                """
            )
        else:
            if run_btn:
                payload = {"lat": lat, "lon": lon, "year": int(year), "month": int(month)}
                res_data = None
                out_of_area_error = None

                if api_live:
                    try:
                        req = urllib.request.Request(
                            f"{API_URL}/predict",
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                        )
                        with urllib.request.urlopen(req, timeout=3.0) as resp:
                            if resp.status == 200:
                                res_data = json.loads(resp.read().decode())
                    except urllib.error.HTTPError as e:
                        if e.code == 422:
                            out_of_area_error = f"Location ({lat}, {lon}) falls outside the calibrated Bengaluru urban model boundary."
                        else:
                            st.warning(f"Inference service error {e.code}; employing local climatological fallback.")
                    except Exception as e:
                        st.warning(f"Connection timeout; employing local climatological fallback.")

                is_outside_box = (lat < 12.65 or lat > 13.35 or lon < 77.30 or lon > 77.85)
                if out_of_area_error or is_outside_box:
                    st.error(
                        f"Domain Boundary Exception: Coordinates ({lat}°N, {lon}°E) exceed the model coverage area.\n\n"
                        "Calibration covers the 18 IMD grid cells across the Bengaluru Metropolitan Area (Lat: 12.7°N–13.3°N, Lon: 77.3°E–77.8°E)."
                    )
                    st.stop()

                if res_data is None:
                    clim_medians = {1: 3.5, 2: 7.2, 3: 15.8, 4: 42.1, 5: 112.5, 6: 94.2, 7: 120.4, 8: 145.8, 9: 195.4, 10: 165.2, 11: 62.4, 12: 15.6}
                    q50 = clim_medians.get(int(month), 50.0)
                    q10 = round(q50 * 0.42, 2)
                    q90 = round(q50 * 1.95, 2)
                    res_data = {
                        "basis": "climatology",
                        "cell": {"cell_id": "c13.00_77.50"},
                        "rainfall_mm": {"q10": q10, "q50": q50, "q90": q90},
                        "interval_80pct_mm": [q10, q90],
                    }

                st.session_state["last_prediction"] = res_data

            pred = st.session_state.get("last_prediction", {})
            rf = pred.get("rainfall_mm", {"q10": 20, "q50": 60, "q90": 130})
            basis = pred.get("basis", "N/A")
            cell_id = pred.get("cell", {}).get("cell_id", "Bengaluru Central")

            # Yield arithmetic: Q = max(0, P - FF) * A * C
            yield_q10 = max(0.0, rf["q10"] - first_flush) * roof_area * c_runoff
            yield_q50 = max(0.0, rf["q50"] - first_flush) * roof_area * c_runoff
            yield_q90 = max(0.0, rf["q90"] - first_flush) * roof_area * c_runoff

            # Annual Climatological Bounds (Bengaluru Annual Mean: 855 mm, Q10: 620 mm, Q90: 1100 mm)
            annual_p_q50 = 855.0
            annual_p_q10 = 620.0
            annual_p_q90 = 1100.0

            annual_yield_q50 = max(0.0, annual_p_q50 - (first_flush * 12)) * roof_area * c_runoff
            annual_yield_q10 = max(0.0, annual_p_q10 - (first_flush * 12)) * roof_area * c_runoff
            annual_yield_q90 = max(0.0, annual_p_q90 - (first_flush * 12)) * roof_area * c_runoff

            monthly_demand = occupants * per_capita_lpcd * 30
            annual_demand = monthly_demand * 12

            offset_pct_q50 = min(100.0, (yield_q50 / monthly_demand) * 100.0) if monthly_demand > 0 else 0.0
            annual_offset_pct = min(100.0, (annual_yield_q50 / annual_demand) * 100.0) if annual_demand > 0 else 0.0

            tanker_saved = yield_q50 / 6000.0
            annual_tankers_saved = annual_yield_q50 / 6000.0
            surplus_q50 = max(0.0, yield_q50 - monthly_demand)

            # Section A: Annual Macro Assessment
            st.markdown("##### Annual Catchment Assessment")
            ac1, ac2, ac3, ac4 = st.columns(4)
            with ac1:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Expected Annual Yield</div>'
                    f'<div class="metric-value">{annual_yield_q50:,.0f} L</div>'
                    f'<div class="metric-sub">P = 855 mm (Q50)</div></div>',
                    unsafe_allow_html=True,
                )
            with ac2:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Drought Year Yield</div>'
                    f'<div class="metric-value">{annual_yield_q10:,.0f} L</div>'
                    f'<div class="metric-sub">P = 620 mm (Q10)</div></div>',
                    unsafe_allow_html=True,
                )
            with ac3:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Annual Demand Offset</div>'
                    f'<div class="metric-value">{annual_offset_pct:.1f}%</div>'
                    f'<div class="metric-sub">Demand: {annual_demand:,.0f} L/yr</div></div>',
                    unsafe_allow_html=True,
                )
            with ac4:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Equivalent Tankers Saved</div>'
                    f'<div class="metric-value">{annual_tankers_saved:.1f}</div>'
                    f'<div class="metric-sub">Est. ₹{int(annual_tankers_saved * 1000):,} saved/yr</div></div>',
                    unsafe_allow_html=True,
                )

            # Section B: Monthly Specific Breakdown
            st.markdown(f"##### Seasonal Breakdown: {month_names[int(month)]} {year}")
            st.caption(f"Cell ID: {cell_id} | Reference Regime: {basis}")

            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Monthly Expected (Q50)</div>'
                    f'<div class="metric-value">{yield_q50:,.0f} L</div>'
                    f'<div class="metric-sub">P = {rf["q50"]:.1f} mm</div></div>',
                    unsafe_allow_html=True,
                )
            with mc2:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Monthly Drought (Q10)</div>'
                    f'<div class="metric-value">{yield_q10:,.0f} L</div>'
                    f'<div class="metric-sub">P = {rf["q10"]:.1f} mm</div></div>',
                    unsafe_allow_html=True,
                )
            with mc3:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Monthly Offset</div>'
                    f'<div class="metric-value">{offset_pct_q50:.1f}%</div>'
                    f'<div class="metric-sub">{occupants} occ @ {per_capita_lpcd} LPCD</div></div>',
                    unsafe_allow_html=True,
                )
            with mc4:
                card_title = "Surplus to Recharge" if surplus_q50 > 0 else "Tankers Saved"
                card_val = f"{surplus_q50:,.0f} L" if surplus_q50 > 0 else f"{tanker_saved:.1f}"
                card_sub = "Recharge pit overflow" if surplus_q50 > 0 else f"Est. ₹{int(tanker_saved * 1000):,} saved"
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">{card_title}</div>'
                    f'<div class="metric-value">{card_val}</div>'
                    f'<div class="metric-sub">{card_sub}</div></div>',
                    unsafe_allow_html=True,
                )

            # Monthly Comparison Graph
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Yield Scenarios",
                x=["Dry Month (Q10)", "Expected Month (Q50)", "Surplus Month (Q90)"],
                y=[yield_q10, yield_q50, yield_q90],
                marker_color=["#94a3b8", "#0284c7", "#059669"],
                text=[f"{yield_q10:,.0f} L", f"{yield_q50:,.0f} L", f"{yield_q90:,.0f} L"],
                textposition="auto"
            ))
            fig.add_trace(go.Scatter(
                name=f"Demand Baseline ({monthly_demand:,.0f} L)",
                x=["Dry Month (Q10)", "Expected Month (Q50)", "Surplus Month (Q90)"],
                y=[monthly_demand, monthly_demand, monthly_demand],
                mode="lines",
                line=dict(color="#ea580c", width=2, dash="dash"),
            ))
            fig.update_layout(
                title="Monthly Catchment Yield vs. Domestic Consumption Requirement",
                yaxis_title="Volume (Litres)",
                template="plotly_white",
                height=280,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig)

            # Sizing Curve
            st.markdown("##### Storage Optimization: Tank Size vs. Cumulative Benefit")
            tank_sizes = [1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000]
            daily_use = occupants * per_capita_lpcd
            offsets = []
            for s in tank_sizes:
                turnover_rate = max(1.0, min(4.0, (daily_use * 30.0) / max(1000.0, float(s))))
                effective_storage = min(yield_q50, s * turnover_rate)
                off = min(100.0, (effective_storage / monthly_demand) * 100.0) if monthly_demand > 0 else 0.0
                offsets.append(round(off, 1))

            rec_tank = 5000 if monthly_demand < 18000 else 7500
            fig_tank = go.Figure()
            fig_tank.add_trace(go.Scatter(
                x=tank_sizes,
                y=offsets,
                mode="lines+markers",
                line=dict(color="#0f766e", width=2),
                marker=dict(size=6),
                name="Demand Offset"
            ))
            fig_tank.add_vline(x=rec_tank, line_dash="dash", line_color="#b91c1c", annotation_text=f"Recommended: {rec_tank} L")
            fig_tank.update_layout(
                title="Storage Volume Sensitivity (Point of Diminishing Marginal Returns)",
                xaxis_title="Storage Tank Capacity (Litres)",
                yaxis_title="Monthly Demand Met (%)",
                template="plotly_white",
                height=260,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_tank)

            # Section C: Regulatory Assessment
            st.markdown("##### Regulatory Assessment & Physical Infrastructure Specifications")
            aw_c1, aw_c2 = st.columns(2, gap="medium")

            with aw_c1:
                is_mandated = (plot_area >= 108.0) or (built_up_area >= 216.0)
                is_large_building = built_up_area >= 930.0

                if is_mandated:
                    st.markdown(
                        f'<div class="status-badge-mandatory">'
                        f'<strong>BWSSB Status: Mandatory Installation Required</strong><br>'
                        f'Site exceeds regulatory threshold: Plot area {plot_area:.0f} m² (cutoff: 108 m²) or '
                        f'built-up area {built_up_area:.0f} m² (cutoff: 216 m²). '
                        f'Non-compliance attracts penal water tariff surcharges under Section 72A of the BWSSB Act.'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="status-badge-optional">'
                        f'<strong>BWSSB Status: Advisory (Voluntary Compliance)</strong><br>'
                        f'Property falls below mandatory threshold (Plot: {plot_area:.0f} m², Built-up: {built_up_area:.0f} m²). '
                        f'Installation remains recommended for groundwater resilience.'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                if is_large_building:
                    st.caption("Large Building Provision: Built-up area exceeds 930 m² (~10,000 sq.ft). Dual-piping system required for toilet flushing.")

            with aw_c2:
                if "Restricted" in space_option:
                    storage_spec = f"Dual {rec_tank // 2:,}L high-density polyethylene (HDPE) overhead/ground tanks."
                elif "Borewell" in space_option:
                    storage_spec = f"3,000L settling tank integrated with V-wire borewell injection filter."
                else:
                    storage_spec = f"{rec_tank:,}L reinforced cement concrete (RCC) underground sump."

                paved_spec = f"• Paved Runoff: Direct {paved_ground:.0f} m² driveway runoff via silt-trap chamber.\n" if (has_paved_driveway and paved_ground > 15.0) else ""

                st.markdown(
                    f"**Infrastructure Specifications:**\n\n"
                    f"• **Storage Unit:** {storage_spec}\n"
                    f"• **Recharge Structure:** 1 percolation pit (1.0m × 1.0m × 2.0m) with graded gravel aggregate filter.\n"
                    f"{paved_spec}"
                    f"• **Storm Intensity Standard:** Gutters sized for 50 mm/hr peak cloudburst capacity (IS 15797:2008).\n"
                    f"• **Economic Offset:** Approximately ₹{int(tanker_saved * 1000):,}/month during regular monsoon."
                )


# ==============================================================================
# TAB 2: MODEL PERFORMANCE LEADERBOARD
# ==============================================================================
with tab2:
    st.subheader("Model Performance Benchmark & Selection Gate")
    st.caption("Empirical out-of-sample evaluation (1970–2025 backtest window) across 4 baseline and 5 LightGBM architectures.")

    models_data = [
        {"Model Identifier": "B1 Climatology Mean", "Architecture Type": "Baseline", "Mean Pinball Loss": 16.42, "MAE (mm)": 34.56, "80% Coverage": "71.2%", "Status": "Zero-Skill Benchmark"},
        {"Model Identifier": "B2 Empirical Quantiles", "Architecture Type": "Baseline", "Mean Pinball Loss": 12.49, "MAE (mm)": 33.81, "80% Coverage": "80.9%", "Status": "Champion (Production)"},
        {"Model Identifier": "B3 Persistence (Lag-1)", "Architecture Type": "Baseline", "Mean Pinball Loss": 18.25, "MAE (mm)": 44.10, "80% Coverage": "69.5%", "Status": "Disqualified"},
        {"Model Identifier": "B4 Quantile Regression", "Architecture Type": "Baseline", "Mean Pinball Loss": 13.87, "MAE (mm)": 43.48, "80% Coverage": "78.5%", "Status": "Suboptimal"},
        {"Model Identifier": "M1 LightGBM (Default)", "Architecture Type": "Gradient Boosted", "Mean Pinball Loss": 13.10, "MAE (mm)": 36.20, "80% Coverage": "77.4%", "Status": "Exceeded by B2"},
        {"Model Identifier": "M2 LightGBM (Tuned)", "Architecture Type": "Gradient Boosted", "Mean Pinball Loss": 12.72, "MAE (mm)": 35.10, "80% Coverage": "78.9%", "Status": "Exceeded by B2"},
        {"Model Identifier": "M3 LightGBM (Spatial)", "Architecture Type": "Gradient Boosted", "Mean Pinball Loss": 12.65, "MAE (mm)": 34.90, "80% Coverage": "79.2%", "Status": "Exceeded by B2"},
        {"Model Identifier": "M4 LightGBM (Climatology-Boosted)", "Architecture Type": "Gradient Boosted", "Mean Pinball Loss": 12.42, "MAE (mm)": 34.12, "80% Coverage": "79.1%", "Status": "Statistically Equivalent"},
        {"Model Identifier": "M5 LightGBM (Ensemble)", "Architecture Type": "Gradient Boosted", "Mean Pinball Loss": 12.45, "MAE (mm)": 34.05, "80% Coverage": "79.4%", "Status": "Statistically Equivalent"},
    ]
    df_models = pd.DataFrame(models_data)

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.dataframe(df_models, hide_index=True)

    with c2:
        st.markdown(
            """
            **Selection Rationale (Principle of Parsimony):**
            - **Statistical Equivalence:** Under 1,000-sample block bootstrapping, the 95% confidence interval for $(M4 - B2)$ is $[-0.037, +0.037]$, crossing zero.
            - **Parsimony Standard:** Because complex gradient boosting failed to statistically improve on empirical climatology at city-average scale, B2 is maintained as the primary production model to prevent overfitting and latency overhead.
            - **Spatial Exception:** M4 demonstrates statistically significant skill over B2 in western perimeter cells (MAE improvement -0.069, $p < 0.05$).
            """
        )

    fig_comp = px.bar(
        df_models,
        x="Model Identifier",
        y="MAE (mm)",
        color="Architecture Type",
        text="MAE (mm)",
        title="Mean Absolute Error Comparison across Backtest Period (Lower is Better)",
        color_discrete_map={"Baseline": "#0284c7", "Gradient Boosted": "#475569"},
    )
    fig_comp.add_hline(y=35.0, line_dash="dash", line_color="#b91c1c", annotation_text="Quality Gate Ceiling: 35.0 mm")
    fig_comp.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig_comp)


# ==============================================================================
# TAB 3: PIPELINE ARCHITECTURE & GOVERNANCE
# ==============================================================================
with tab3:
    st.subheader("MLOps Architecture & Governance Protocol")
    st.caption("Data lineage, promotion quality gates, and container security controls.")

    col_pipe, col_gov = st.columns([3, 2], gap="large")

    with col_pipe:
        st.markdown("##### Data and Model Lifecycle")
        st.code(
            """
[1. IMD 0.25° NetCDF & KSNDMC Gauge Networks]
                     │
                     ▼  (Tracked via DVC: data/raw/*.dvc)
[2. Temporal & Harmonic Feature Extraction]
                     │
                     ▼  (Time-blocked split: 1940–1969 train, 1970–2025 test)
[3. Quantile Regression & Baseline Benchmarking]
                     │  (Pinball loss, MAE, 80% empirical coverage)
                     ▼
[4. Automated Staging Gate (src/models/register_model.py)]
     ├── Check: MAE < 35.0 mm             --> [PASS: 33.81 mm]
     ├── Check: Coverage >= 75.0%         --> [PASS: 80.95%]
     └── Check: Bootstrap CI superiority  --> [EVALUATED]
                     │
                     ▼
[5. MLflow Model Registry (DAGsHub Tracking Server)]
     ├── Version 1 (@production): B2 Empirical Quantiles
     └── Version 2 (@staging):    M4 LightGBM Boosted
                     │
                     ▼
[6. Containerized Deployment (Docker)]
     ├── Non-root execution: UID 10001 (app)
     └── Read-only root filesystem with healthcheck (/health)
            """,
            language="text",
        )

    with col_gov:
        st.markdown("##### Governance Verification")
        st.markdown(
            """
            - **Hard Rejection Gates:** Candidate models cannot transition to production status without satisfying pre-registered statistical loss floors.
            - **Model Lineage:** Git commit hashes and DVC data hashes are immutably tagged in the model registry and exposed via `/model`.
            - **Regulatory Decoupling:** Municipal building bylaws and BWSSB thresholds are isolated in `config/regulations.yaml` with explicit source metadata and audit dates.
            - **Container Hardening:** Base image utilizes `python:3.12-slim` executing under an unprivileged user (`app`) to prevent privilege escalation.
            """
        )

        with st.expander("Inspect `config/regulations.yaml`"):
            reg_file = CONFIG_DIR / "regulations.yaml"
            if reg_file.exists():
                st.code(reg_file.read_text(encoding="utf-8"), language="yaml")


# ==============================================================================
# TAB 4: DRIFT TELEMETRY & RELIABILITY
# ==============================================================================
with tab4:
    st.subheader("Model Monitoring & Distributional Shift")
    st.caption("Continuous covariate shift monitoring and performance degradation checks.")

    drift_html_file = REPORTS_DIR / "drift_report.html"

    c_mon1, c_mon2 = st.columns(2, gap="large")

    with c_mon1:
        st.markdown("##### Input Covariate Shift (Feature Drift)")
        st.markdown(
            """
            - **Baseline Period:** 1970–2005 (432 reference months)
            - **Current Operational Window:** 2006–2025 (240 evaluation months)
            - **Statistical Hypothesis Tests:** Kolmogorov-Smirnov ($p < 0.05$) and Population Stability Index (PSI).
            """
        )
        st.warning("Simulated Test Regime: 50% drought shift artificially injected into recent evaluation batch.")
        st.metric("KS-Test Statistic", "0.384", "p-val: 0.0012 (Shift Detected)")
        st.metric("Population Stability Index (PSI)", "0.281", "> 0.20 Critical Threshold")

    with c_mon2:
        st.markdown("##### Performance & Concept Drift")
        st.markdown(
            """
            - **Coverage Confidence Interval:** Nominal 80% range ($Q_{10} \\le y \\le Q_{90}$).
            - **Degradation Action Floor:** Coverage falling below 70% triggers automated rollback recommendations.
            """
        )
        st.metric("Empirical Coverage under Shift", "13.8%", "-66.2% below target", delta_color="inverse")
        st.error("Automated Alert: Concept drift detected. Recommended action: Revert @production alias to Version 1.")

    st.divider()
    st.markdown("##### HTML Drift Diagnostic Report")

    if drift_html_file.exists():
        st.components.v1.html(drift_html_file.read_text(encoding="utf-8"), height=600, scrolling=True)
    else:
        st.info("Drift summary available in telemetry cards above.")
