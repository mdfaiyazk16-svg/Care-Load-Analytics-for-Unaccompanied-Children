"""
Anomaly Detection Module

Project:
System Capacity & Care Load Analytics for
Unaccompanied Children (UAC)

Purpose:
Identify:
- Reporting anomalies
- Capacity stress periods
- Abnormal load changes
- Sustained pressure windows
"""

import os
import pandas as pd
import numpy as np


class AnomalyDetection:

    def __init__(
        self,
        input_path="data/processed/final_ml_dataset.csv",
        output_path="data/processed/anomaly_report.csv"
    ):
        self.input_path = input_path
        self.output_path = output_path
        self.df = None


    # ------------------------------------------------
    # Load Dataset
    # ------------------------------------------------
    def load_data(self):

        self.df = pd.read_csv(
            self.input_path,
            parse_dates=["Date"]
        )

        print("\nFinal dataset loaded successfully.")
        print(f"Dataset shape: {self.df.shape}")


    # ------------------------------------------------
    # Logical Data Validation
    # ------------------------------------------------
    def detect_logic_anomalies(self):

        self.df["cbp_transfer_violation"] = (
            self.df["cbp_transfer"] >
            self.df["cbp_custody"]
        ).astype(int)

        self.df["hhs_discharge_violation"] = (
            self.df["hhs_discharge"] >
            self.df["hhs_care"]
        ).astype(int)

        print(
            "Logical anomaly detection completed."
        )


    # ------------------------------------------------
    # Capacity Stress Detection
    # ------------------------------------------------
    def detect_capacity_stress(self):

        # Top 10% load periods
        load_threshold = (
            self.df["total_system_load"]
            .quantile(0.90)
        )

        self.df["high_system_load"] = (
            self.df["total_system_load"] >=
            load_threshold
        ).astype(int)


        # Top 10% intake pressure
        intake_threshold = (
            self.df["net_intake"]
            .quantile(0.90)
        )

        self.df["high_net_intake_pressure"] = (
            self.df["net_intake"] >=
            intake_threshold
        ).astype(int)


        print(
            "Capacity stress detection completed."
        )


    # ------------------------------------------------
    # Sudden Load Change Detection
    # ------------------------------------------------
    def detect_sudden_changes(self):

        self.df["daily_load_change"] = (
            self.df["total_system_load"]
            .diff()
            .fillna(0)
        )


        mean_change = (
            self.df["daily_load_change"]
            .mean()
        )

        std_change = (
            self.df["daily_load_change"]
            .std()
        )


        if std_change == 0:
            self.df["load_change_zscore"] = 0
        else:
            self.df["load_change_zscore"] = (
                (
                    self.df["daily_load_change"]
                    - mean_change
                )
                / std_change
            )


        self.df["sudden_load_change"] = (
            self.df["load_change_zscore"]
            .abs() >= 3
        ).astype(int)


        print(
            "Sudden load change detection completed."
        )


    # ------------------------------------------------
    # Sustained Pressure Detection
    # ------------------------------------------------
    def detect_sustained_pressure(self):

        # Uses previously created
        # 7-day moving average feature

        threshold = (
            self.df["system_load_ma_7"]
            .quantile(0.90)
        )

        self.df["sustained_high_pressure"] = (
            self.df["system_load_ma_7"]
            >= threshold
        ).astype(int)


        print(
            "Sustained pressure detection completed."
        )


    # ------------------------------------------------
    # Create Overall Anomaly Score
    # ------------------------------------------------
    def create_anomaly_score(self):

        anomaly_columns = [
            "cbp_transfer_violation",
            "hhs_discharge_violation",
            "high_system_load",
            "high_net_intake_pressure",
            "sudden_load_change",
            "sustained_high_pressure"
        ]


        self.df["anomaly_score"] = (
            self.df[anomaly_columns]
            .sum(axis=1)
        )


        self.df["is_anomaly"] = (
            self.df["anomaly_score"] > 0
        ).astype(int)


        print(
            "Overall anomaly score created."
        )


    # ------------------------------------------------
    # Summary Report
    # ------------------------------------------------
    def print_summary(self):

        print("\n========== ANOMALY SUMMARY ==========")

        columns = [
            "cbp_transfer_violation",
            "hhs_discharge_violation",
            "high_system_load",
            "high_net_intake_pressure",
            "sudden_load_change",
            "sustained_high_pressure",
            "is_anomaly"
        ]


        for col in columns:
            count = self.df[col].sum()
            print(f"{col}: {count}")

        print(
            "\nTotal records:",
            len(self.df)
        )


    # ------------------------------------------------
    # Save Report
    # ------------------------------------------------
    def save_data(self):

        os.makedirs(
            os.path.dirname(self.output_path),
            exist_ok=True
        )

        self.df.to_csv(
            self.output_path,
            index=False
        )

        print(
            f"\nAnomaly report saved at:"
            f"\n{self.output_path}"
        )


    # ------------------------------------------------
    # Complete Pipeline
    # ------------------------------------------------
    def run(self):

        print(
            "\n========== ANOMALY DETECTION STARTED =========="
        )

        self.load_data()

        self.detect_logic_anomalies()

        self.detect_capacity_stress()

        self.detect_sudden_changes()

        self.detect_sustained_pressure()

        self.create_anomaly_score()

        self.print_summary()

        self.save_data()

        print(
            "\n========== ANOMALY DETECTION COMPLETED =========="
        )

        return self.df


# ------------------------------------------------
# Main Execution
# ------------------------------------------------

if __name__ == "__main__":

    detector = AnomalyDetection()

    anomaly_df = detector.run()

    print("\nFirst 5 anomaly records:")
    print(anomaly_df.head())