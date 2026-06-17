"""
Streamlit Dashboard

Project:
System Capacity & Care Load Analytics for
Unaccompanied Children (UAC)

Purpose:
Interactive dashboard for monitoring:
- CBP and HHS care load
- System capacity
- Intake pressure
- Backlog trends
- Anomaly detection
- Future forecasts
"""


# ============================================================
# Import Libraries
# ============================================================

import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# Streamlit Page Configuration
# ============================================================

st.set_page_config(
    page_title="UAC Care Load Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# Custom Dashboard Styling
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #f5f7fa;
    }

    .title {
        font-size: 35px;
        font-weight: bold;
        color: #1f4e79;
        text-align: center;
    }

    .subtitle {
        font-size: 18px;
        color: #555555;
        text-align: center;
        margin-bottom: 20px;
    }

    .metric-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #dddddd;
        text-align: center;
        box-shadow: 2px 2px 8px #cccccc;
    }

    .sidebar .sidebar-content {
        background-color: #eef2f7;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Dashboard Header
# ============================================================

st.markdown(
    """
    <div class="title">
    System Capacity & Care Load Analytics
    </div>

    <div class="subtitle">
    Unaccompanied Children (UAC) Healthcare Monitoring Dashboard
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# File Paths
# ============================================================

DATA_PATH = "data/processed/final_ml_dataset.csv"

ANOMALY_PATH = (
    "data/processed/anomaly_report.csv"
)

FORECAST_PATH = (
    "data/processed/forecast_results.csv"
)


# ============================================================
# Data Loading Functions
# ============================================================

@st.cache_data
def load_main_data():

    if not os.path.exists(DATA_PATH):

        st.error(
            "Main processed dataset not found."
        )
        st.stop()

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"]
    )

    df.sort_values(
        "Date",
        inplace=True
    )

    return df


@st.cache_data
def load_anomaly_data():

    if not os.path.exists(ANOMALY_PATH):

        st.error(
            "Anomaly report file not found."
        )
        st.stop()

    df = pd.read_csv(
        ANOMALY_PATH,
        parse_dates=["Date"]
    )

    return df


@st.cache_data
def load_forecast_data():

    if not os.path.exists(FORECAST_PATH):

        st.error(
            "Forecast results file not found."
        )
        st.stop()

    df = pd.read_csv(
        FORECAST_PATH,
        parse_dates=["Date"]
    )

    return df


# ============================================================
# Load All Data
# ============================================================

main_df = load_main_data()

anomaly_df = load_anomaly_data()

forecast_df = load_forecast_data()


# ============================================================
# Dataset Validation
# ============================================================

required_columns = [
    "Date",
    "total_system_load",
    "cbp_custody",
    "hhs_care",
    "net_intake",
    "backlog_indicator"
]


missing_columns = [
    col for col in required_columns
    if col not in main_df.columns
]


if missing_columns:

    st.error(
        f"Missing columns: {missing_columns}"
    )

    st.stop()


# ============================================================
# Sidebar Controls
# ============================================================

st.sidebar.header(
    "Dashboard Controls"
)


# Date Range Filter

min_date = (
    main_df["Date"]
    .min()
    .date()
)


max_date = (
    main_df["Date"]
    .max()
    .date()
)


selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)


# Handle single date selection

if len(selected_dates) == 2:

    start_date, end_date = selected_dates

else:

    start_date = min_date

    end_date = max_date


# Filter main data

filtered_df = main_df[
    (main_df["Date"].dt.date >= start_date)
    &
    (main_df["Date"].dt.date <= end_date)
]


# Metric Selector

available_metrics = [
    "total_system_load",
    "cbp_custody",
    "hhs_care",
    "net_intake",
    "backlog_indicator"
]


selected_metrics = st.sidebar.multiselect(
    "Select Metrics",
    available_metrics,
    default=[
        "total_system_load",
        "net_intake"
    ]
)


# Display dataset information

st.sidebar.markdown("---")

st.sidebar.write(
    "Total Records:",
    len(filtered_df)
)

st.sidebar.write(
    "Date Range:"
)

st.sidebar.write(
    f"{start_date} to {end_date}"
)


# ============================================================
# Data Ready for Dashboard
# ============================================================

st.success(
    "Dashboard data loaded successfully."
)

# ============================================================
# KPI SUMMARY SECTION
# ============================================================

st.markdown("---")

st.header("📌 UAC System Capacity Overview")


# Calculate KPI values

current_load = (
    filtered_df["total_system_load"]
    .iloc[-1]
)

average_load = (
    filtered_df["total_system_load"]
    .mean()
)

maximum_load = (
    filtered_df["total_system_load"]
    .max()
)

net_pressure = (
    filtered_df["net_intake"]
    .mean()
)


# Create KPI cards

col1, col2, col3, col4 = st.columns(4)


with col1:
    st.metric(
        label="Current Total Children Under Care",
        value=f"{int(current_load):,}"
    )


with col2:
    st.metric(
        label="Average System Load",
        value=f"{int(average_load):,}"
    )


with col3:
    st.metric(
        label="Peak Capacity Load",
        value=f"{int(maximum_load):,}"
    )


with col4:
    st.metric(
        label="Average Net Intake Pressure",
        value=f"{net_pressure:.2f}"
    )


# ============================================================
# SELECTED METRIC TREND ANALYSIS
# ============================================================

st.markdown("---")

st.subheader("📈 Selected Care Metrics Trend")


if len(selected_metrics) > 0:

    trend_fig = px.line(
        filtered_df,
        x="Date",
        y=selected_metrics,
        title="Healthcare Capacity Metrics Over Time"
    )

    trend_fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Number of Children",
        height=500
    )

    st.plotly_chart(
        trend_fig,
        use_container_width=True
    )

else:

    st.warning(
        "Please select at least one metric from the sidebar."
    )


# ============================================================
# TOTAL SYSTEM LOAD OVERVIEW
# ============================================================

st.markdown("---")

st.subheader("🏥 Total UAC System Care Load")


system_load_fig = px.area(
    filtered_df,
    x="Date",
    y="total_system_load",
    title="Total Children Under CBP and HHS Care"
)


system_load_fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Children Under Care",
    height=500
)


st.plotly_chart(
    system_load_fig,
    use_container_width=True
)


# ============================================================
# CBP VS HHS LOAD COMPARISON
# ============================================================

st.markdown("---")

st.subheader("⚖️ CBP Custody vs HHS Care Comparison")


comparison_fig = go.Figure()


comparison_fig.add_trace(
    go.Scatter(
        x=filtered_df["Date"],
        y=filtered_df["cbp_custody"],
        mode="lines",
        name="CBP Custody"
    )
)


comparison_fig.add_trace(
    go.Scatter(
        x=filtered_df["Date"],
        y=filtered_df["hhs_care"],
        mode="lines",
        name="HHS Care"
    )
)


comparison_fig.update_layout(
    title="Comparison of CBP and HHS Active Care Load",
    xaxis_title="Date",
    yaxis_title="Number of Children",
    height=500
)


st.plotly_chart(
    comparison_fig,
    use_container_width=True
)


# ============================================================
# NET INTAKE PRESSURE ANALYSIS
# ============================================================

st.markdown("---")

st.subheader("🚨 Net Intake Pressure Monitoring")


net_fig = go.Figure()


# Net intake line

net_fig.add_trace(
    go.Scatter(
        x=filtered_df["Date"],
        y=filtered_df["net_intake"],
        mode="lines",
        name="Net Intake"
    )
)


# Zero reference line

net_fig.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Balanced Inflow/Outflow"
)


net_fig.update_layout(
    title=(
        "Net Intake Pressure "
        "(Transfers into HHS - Discharges)"
    ),
    xaxis_title="Date",
    yaxis_title="Net Children Added",
    height=500
)


st.plotly_chart(
    net_fig,
    use_container_width=True
)


# ============================================================
# QUICK INTERPRETATION PANEL
# ============================================================

st.markdown("---")

st.subheader("🧾 Capacity Interpretation")


latest_net = (
    filtered_df["net_intake"]
    .iloc[-1]
)


if latest_net > 0:

    st.warning(
        """
        Increasing care pressure detected.

        More children are entering the care
        system than being discharged.
        Continued positive intake may lead
        to backlog accumulation.
        """
    )

elif latest_net < 0:

    st.success(
        """
        Capacity relief detected.

        Discharges currently exceed incoming
        transfers, reducing system burden.
        """
    )

else:

    st.info(
        """
        System is balanced.

        Incoming transfers and discharges
        are currently equal.
        """
    )

    # ============================================================
# BACKLOG ACCUMULATION ANALYSIS
# ============================================================

st.markdown("---")

st.subheader("📚 Backlog Accumulation Trend")


backlog_fig = px.area(
    filtered_df,
    x="Date",
    y="backlog_indicator",
    title="Accumulated Care Pressure Over Time"
)

backlog_fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Backlog Level",
    height=500
)

st.plotly_chart(
    backlog_fig,
    use_container_width=True
)


# ============================================================
# ROLLING SYSTEM LOAD TRENDS
# ============================================================

st.markdown("---")

st.subheader("📊 System Capacity Trend Analysis")


rolling_df = filtered_df.copy()


# Calculate rolling statistics for visualization
rolling_df["7-Day Average"] = (
    rolling_df["total_system_load"]
    .rolling(window=7)
    .mean()
)


rolling_df["14-Day Average"] = (
    rolling_df["total_system_load"]
    .rolling(window=14)
    .mean()
)


rolling_fig = go.Figure()


rolling_fig.add_trace(
    go.Scatter(
        x=rolling_df["Date"],
        y=rolling_df["total_system_load"],
        mode="lines",
        name="Daily Load"
    )
)


rolling_fig.add_trace(
    go.Scatter(
        x=rolling_df["Date"],
        y=rolling_df["7-Day Average"],
        mode="lines",
        name="7-Day Average"
    )
)


rolling_fig.add_trace(
    go.Scatter(
        x=rolling_df["Date"],
        y=rolling_df["14-Day Average"],
        mode="lines",
        name="14-Day Average"
    )
)


rolling_fig.update_layout(
    title="Daily vs Rolling System Load Trends",
    xaxis_title="Date",
    yaxis_title="Children Under Care",
    height=500
)


st.plotly_chart(
    rolling_fig,
    use_container_width=True
)


# ============================================================
# SYSTEM LOAD VOLATILITY ANALYSIS
# ============================================================

st.markdown("---")

st.subheader("📉 Care Load Volatility Index")


volatility_df = filtered_df.copy()


volatility_df["7-Day Volatility"] = (
    volatility_df["total_system_load"]
    .rolling(window=7)
    .std()
)


volatility_fig = px.line(
    volatility_df,
    x="Date",
    y="7-Day Volatility",
    title="Short-Term Capacity Stability"
)


volatility_fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Standard Deviation",
    height=450
)


st.plotly_chart(
    volatility_fig,
    use_container_width=True
)


# ============================================================
# CAPACITY STRESS / ANOMALY MONITORING
# ============================================================

st.markdown("---")

st.subheader("⚠️ Capacity Stress Detection")


# Merge anomaly results with historical data
anomaly_display = anomaly_df.copy()


if "is_anomaly" in anomaly_display.columns:

    stress_days = anomaly_display[
        anomaly_display["is_anomaly"] == 1
    ]

    normal_days = anomaly_display[
        anomaly_display["is_anomaly"] == 0
    ]


    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "Normal Days",
            len(normal_days)
        )


    with col2:

        st.metric(
            "Stress/Anomaly Days",
            len(stress_days)
        )


    anomaly_chart = px.scatter(
        anomaly_display,
        x="Date",
        y="total_system_load",
        color="is_anomaly",
        title="Detected Capacity Stress Periods",
        labels={
            "is_anomaly": "Anomaly Status"
        }
    )


    st.plotly_chart(
        anomaly_chart,
        use_container_width=True
    )


else:

    st.warning(
        "Anomaly information is not available."
    )


# ============================================================
# FUTURE SYSTEM LOAD FORECAST
# ============================================================

st.markdown("---")

st.subheader("🔮 Future Capacity Forecast")


forecast_chart = go.Figure()


# Historical system load
forecast_chart.add_trace(
    go.Scatter(
        x=main_df["Date"],
        y=main_df["total_system_load"],
        mode="lines",
        name="Historical Load"
    )
)


# Predicted future load
forecast_chart.add_trace(
    go.Scatter(
        x=forecast_df["Date"],
        y=forecast_df["forecast_total_system_load"],
        mode="lines+markers",
        name="Forecast Load"
    )
)


forecast_chart.update_layout(
    title="Historical vs Forecasted Total System Load",
    xaxis_title="Date",
    yaxis_title="Children Under Care",
    height=550
)


st.plotly_chart(
    forecast_chart,
    use_container_width=True
)


# ============================================================
# FORECAST CAPACITY PRESSURE SUMMARY
# ============================================================

st.markdown("---")

st.subheader("🏥 Forecast Capacity Pressure")


if "capacity_pressure" in forecast_df.columns:

    pressure_counts = (
        forecast_df["capacity_pressure"]
        .value_counts()
        .reset_index()
    )


    pressure_counts.columns = [
        "Pressure Level",
        "Number of Forecast Days"
    ]


    pressure_fig = px.bar(
        pressure_counts,
        x="Pressure Level",
        y="Number of Forecast Days",
        title="Expected Future Capacity Pressure"
    )


    st.plotly_chart(
        pressure_fig,
        use_container_width=True
    )


    st.dataframe(
        forecast_df,
        use_container_width=True
    )


else:

    st.warning(
        "Forecast pressure information not found."
    )

    # ============================================================
# DOWNLOAD CENTER
# ============================================================

st.markdown("---")

st.header("📥 Data Export Center")


col1, col2, col3 = st.columns(3)


# Download processed historical dataset
with col1:

    historical_csv = (
        main_df
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        label="Download Historical Data",
        data=historical_csv,
        file_name="uac_processed_historical_data.csv",
        mime="text/csv"
    )


# Download anomaly report
with col2:

    anomaly_csv = (
        anomaly_df
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        label="Download Capacity Stress Report",
        data=anomaly_csv,
        file_name="uac_capacity_stress_report.csv",
        mime="text/csv"
    )


# Download forecast report
with col3:

    forecast_csv = (
        forecast_df
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        label="Download Future Forecast Report",
        data=forecast_csv,
        file_name="uac_future_capacity_forecast.csv",
        mime="text/csv"
    )


# ============================================================
# EXECUTIVE SUMMARY
# ============================================================

st.markdown("---")

st.header("📋 Executive Summary")


latest_load = int(
    main_df["total_system_load"].iloc[-1]
)

average_load = int(
    main_df["total_system_load"].mean()
)

highest_load = int(
    main_df["total_system_load"].max()
)

latest_net_intake = (
    main_df["net_intake"].iloc[-1]
)


st.write(
    f"""
    The Unaccompanied Children (UAC) care system currently manages
    approximately **{latest_load:,} children** under combined CBP and
    HHS responsibility.

    The historical average system load is approximately
    **{average_load:,} children**, while the highest observed capacity
    reached **{highest_load:,} children**.

    Current net intake pressure is **{latest_net_intake:.2f}**.
    Positive values indicate increasing demand pressure, while
    negative values indicate system relief.
    """
)


# ============================================================
# CURRENT SYSTEM STATUS
# ============================================================

st.markdown("---")

st.header("🚦 Current Capacity Status")


if latest_net_intake > 0:

    st.warning(
        """
        ### Increasing Capacity Pressure Detected

        - Incoming transfers exceed current discharges.
        - Continued growth may increase shelter demand.
        - Additional healthcare and support resources
          may be required.
        """
    )


elif latest_net_intake < 0:

    st.success(
        """
        ### System Relief Observed

        - Discharges are currently exceeding new transfers.
        - Overall care burden is decreasing.
        - Existing capacity is experiencing relief.
        """
    )


else:

    st.info(
        """
        ### Stable System Condition

        - Transfers and discharges are balanced.
        - No immediate increase in care burden is detected.
        """
    )


# ============================================================
# FORECAST INSIGHTS
# ============================================================

st.markdown("---")

st.header("🔎 Future Capacity Outlook")


if "capacity_pressure" in forecast_df.columns:

    high_pressure_days = (
        forecast_df["capacity_pressure"]
        == "High"
    ).sum()

    moderate_pressure_days = (
        forecast_df["capacity_pressure"]
        == "Moderate"
    ).sum()

    low_pressure_days = (
        forecast_df["capacity_pressure"]
        == "Low"
    ).sum()


    col1, col2, col3 = st.columns(3)


    with col1:
        st.metric(
            "High Pressure Days",
            high_pressure_days
        )


    with col2:
        st.metric(
            "Moderate Pressure Days",
            moderate_pressure_days
        )


    with col3:
        st.metric(
            "Low Pressure Days",
            low_pressure_days
        )


    if high_pressure_days > 0:

        st.error(
            """
            Forecast indicates future periods of
            high system pressure. Policymakers should
            consider capacity expansion and staffing
            adjustments.
            """
        )

    else:

        st.success(
            """
            Forecast does not indicate critical
            future capacity strain within the
            prediction window.
            """
        )


# ============================================================
# DASHBOARD INFORMATION
# ============================================================

st.markdown("---")

st.header("ℹ️ Dashboard Information")


st.info(
    """
    **System Capacity & Care Load Analytics for 
    Unaccompanied Children (UAC)**

    This dashboard provides a data-driven framework for
    monitoring the UAC care pipeline using historical
    operational records, anomaly detection, and
    machine learning-based forecasting.

    Main analytical components include:

    • CBP and HHS care load monitoring  
    • Intake and discharge balance analysis  
    • Backlog pressure tracking  
    • Capacity stress identification  
    • Future system load forecasting  

    Developed as an MCA (Machine Learning & AI)
    healthcare analytics project.
    """
)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <center>
    <h4>
    UAC System Capacity Analytics Dashboard
    </h4>

    <p>
    Powered by Python, Streamlit, Machine Learning,
    Time-Series Forecasting, and Data Analytics
    </p>

    <p>
    © 2026 Healthcare Capacity Analytics Project
    </p>
    </center>
    """,
    unsafe_allow_html=True
)
