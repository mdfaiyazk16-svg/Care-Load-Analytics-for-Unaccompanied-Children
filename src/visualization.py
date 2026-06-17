"""
Visualization Module

Project:
System Capacity & Care Load Analytics for
Unaccompanied Children (UAC)

Purpose:
Generate analytical charts for reporting,
dashboard integration, and stakeholder analysis.

Outputs:
outputs/plots/*.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


class Visualization:

    def __init__(
        self,
        data_path="data/processed/final_ml_dataset.csv",
        anomaly_path="data/processed/anomaly_report.csv",
        forecast_path="data/processed/forecast_results.csv",
        output_dir="outputs/plots"
    ):

        self.data_path = data_path
        self.anomaly_path = anomaly_path
        self.forecast_path = forecast_path
        self.output_dir = output_dir


    # ------------------------------------------------
    # Load all datasets
    # ------------------------------------------------
    def load_data(self):

        self.df = pd.read_csv(
            self.data_path,
            parse_dates=["Date"]
        )

        self.anomaly_df = pd.read_csv(
            self.anomaly_path,
            parse_dates=["Date"]
        )

        self.forecast_df = pd.read_csv(
            self.forecast_path,
            parse_dates=["Date"]
        )

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

        print("All datasets loaded successfully.")


    # ------------------------------------------------
    # Helper function to save plots
    # ------------------------------------------------
    def save_plot(self, filename):

        path = os.path.join(
            self.output_dir,
            filename
        )

        plt.tight_layout()

        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {path}")


    # ------------------------------------------------
    # 1. Total System Load Trend
    # ------------------------------------------------
    def plot_system_load(self):

        plt.figure(figsize=(12, 6))

        plt.plot(
            self.df["Date"],
            self.df["total_system_load"]
        )

        plt.title(
            "Total System Care Load Over Time"
        )

        plt.xlabel("Date")
        plt.ylabel("Children Under Care")

        self.save_plot(
            "system_load_trend.png"
        )


    # ------------------------------------------------
    # 2. CBP vs HHS Comparison
    # ------------------------------------------------
    def plot_cbp_hhs_comparison(self):

        plt.figure(figsize=(12,6))

        plt.plot(
            self.df["Date"],
            self.df["cbp_custody"]
        )

        plt.plot(
            self.df["Date"],
            self.df["hhs_care"]
        )

        plt.title(
            "CBP Custody vs HHS Care Load"
        )

        plt.xlabel("Date")
        plt.ylabel("Number of Children")

        plt.legend([
            "CBP Custody",
            "HHS Care"
        ])

        self.save_plot(
            "cbp_vs_hhs_comparison.png"
        )


    # ------------------------------------------------
    # 3. Net Intake Pressure
    # ------------------------------------------------
    def plot_net_intake(self):

        plt.figure(figsize=(12,6))

        plt.plot(
            self.df["Date"],
            self.df["net_intake"]
        )

        plt.axhline(
            y=0,
            linestyle="--"
        )

        plt.title(
            "Net Intake Pressure Trend"
        )

        plt.xlabel("Date")
        plt.ylabel(
            "Transfers - Discharges"
        )

        self.save_plot(
            "net_intake_trend.png"
        )


    # ------------------------------------------------
    # 4. Backlog Trend
    # ------------------------------------------------
    def plot_backlog(self):

        plt.figure(figsize=(12,6))

        plt.plot(
            self.df["Date"],
            self.df["backlog_indicator"]
        )

        plt.title(
            "Backlog Accumulation Trend"
        )

        plt.xlabel("Date")
        plt.ylabel(
            "Cumulative Net Intake"
        )

        self.save_plot(
            "backlog_trend.png"
        )


    # ------------------------------------------------
    # 5. Rolling Capacity Trends
    # ------------------------------------------------
    def plot_rolling_average(self):

        plt.figure(figsize=(12,6))

        plt.plot(
            self.df["Date"],
            self.df["total_system_load"]
        )

        plt.plot(
            self.df["Date"],
            self.df["system_load_ma_7"]
        )

        plt.plot(
            self.df["Date"],
            self.df["system_load_ma_14"]
        )

        plt.title(
            "7-Day and 14-Day Capacity Trends"
        )

        plt.xlabel("Date")
        plt.ylabel("System Load")

        plt.legend([
            "Daily",
            "7-Day Average",
            "14-Day Average"
        ])

        self.save_plot(
            "rolling_capacity_trend.png"
        )


    # ------------------------------------------------
    # 6. Load Volatility
    # ------------------------------------------------
    def plot_volatility(self):

        plt.figure(figsize=(12,6))

        plt.plot(
            self.df["Date"],
            self.df["system_load_volatility_7"]
        )

        plt.title(
            "System Load Volatility"
        )

        plt.xlabel("Date")
        plt.ylabel(
            "7-Day Standard Deviation"
        )

        self.save_plot(
            "system_load_volatility.png"
        )


    # ------------------------------------------------
    # 7. Capacity Stress Distribution
    # ------------------------------------------------
    def plot_anomaly_distribution(self):

        plt.figure(figsize=(7,5))

        counts = (
            self.anomaly_df["is_anomaly"]
            .value_counts()
            .sort_index()
        )

        plt.bar(
            ["Normal", "Stress/Anomaly"],
            counts.values
        )

        plt.title(
            "Capacity Stress Distribution"
        )

        plt.ylabel(
            "Number of Days"
        )

        self.save_plot(
            "anomaly_distribution.png"
        )


    # ------------------------------------------------
    # 8. Future Forecast Visualization
    # ------------------------------------------------
    def plot_forecast(self):

        plt.figure(figsize=(12,6))

        # Historical data
        plt.plot(
            self.df["Date"],
            self.df["total_system_load"]
        )

        # Forecast data
        plt.plot(
            self.forecast_df["Date"],
            self.forecast_df[
                "forecast_total_system_load"
            ]
        )

        plt.title(
            "Historical and Forecasted System Load"
        )

        plt.xlabel("Date")
        plt.ylabel(
            "Children Under Care"
        )

        plt.legend([
            "Historical Load",
            "Forecast Load"
        ])

        self.save_plot(
            "forecast_plot.png"
        )


    # ------------------------------------------------
    # Execute all visualizations
    # ------------------------------------------------
    def run(self):

        print(
            "\n========== VISUALIZATION STARTED =========="
        )

        self.load_data()

        self.plot_system_load()

        self.plot_cbp_hhs_comparison()

        self.plot_net_intake()

        self.plot_backlog()

        self.plot_rolling_average()

        self.plot_volatility()

        self.plot_anomaly_distribution()

        self.plot_forecast()

        print(
            "\n========== VISUALIZATION COMPLETED =========="
        )

        print(
            f"\nAll charts saved in: {self.output_dir}"
        )


# ------------------------------------------------
# Main Execution
# ------------------------------------------------

if __name__ == "__main__":

    visualizer = Visualization()

    visualizer.run()