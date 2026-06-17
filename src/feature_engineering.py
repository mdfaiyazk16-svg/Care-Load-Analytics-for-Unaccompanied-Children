"""
Feature Engineering Module

Project:
System Capacity & Care Load Analytics for Unaccompanied Children (UAC)

Purpose:
Create healthcare capacity indicators, trends,
rolling statistics, and time-based features.

No Data Leakage:
- Uses only historical and current information
- No future values are accessed
"""

import os
import pandas as pd
import numpy as np


class FeatureEngineering:

    def __init__(
        self,
        input_path="data/processed/cleaned_data.csv",
        output_path="data/processed/final_ml_dataset.csv"
    ):

        self.input_path = input_path
        self.output_path = output_path
        self.df = None


    # ------------------------------------------------
    # Load Clean Dataset
    # ------------------------------------------------
    def load_data(self):

        self.df = pd.read_csv(
            self.input_path,
            parse_dates=["Date"]
        )

        print("\nCleaned dataset loaded successfully.")
        print(f"Dataset shape: {self.df.shape}")


    # ------------------------------------------------
    # Create Core Healthcare KPIs
    # ------------------------------------------------
    def create_capacity_metrics(self):

        # Total children under care
        self.df["total_system_load"] = (
            self.df["cbp_custody"]
            +
            self.df["hhs_care"]
        )

        # Daily pressure on HHS system
        self.df["net_intake"] = (
            self.df["cbp_transfer"]
            -
            self.df["hhs_discharge"]
        )

        # Backlog accumulation over time
        self.df["backlog_indicator"] = (
            self.df["net_intake"]
            .cumsum()
        )

        print("Core capacity metrics created.")


    # ------------------------------------------------
    # Growth Rate Calculation
    # ------------------------------------------------
    def create_growth_features(self):

        self.df["care_load_growth_rate"] = (
            self.df["total_system_load"]
            .pct_change()
        )

        # First row has no previous day
        self.df["care_load_growth_rate"] = (
            self.df["care_load_growth_rate"]
            .fillna(0)
        )

        print("Growth rate feature created.")


    # ------------------------------------------------
    # Rolling Averages
    # ------------------------------------------------
    def create_rolling_averages(self):

        windows = [7, 14]

        for window in windows:

            self.df[f"system_load_ma_{window}"] = (
                self.df["total_system_load"]
                .rolling(
                    window=window,
                    min_periods=1
                )
                .mean()
            )

            self.df[f"net_intake_ma_{window}"] = (
                self.df["net_intake"]
                .rolling(
                    window=window,
                    min_periods=1
                )
                .mean()
            )

        print("Rolling averages created.")


    # ------------------------------------------------
    # Volatility Indicators
    # ------------------------------------------------
    def create_volatility_features(self):

        windows = [7, 14]

        for window in windows:

            self.df[f"system_load_volatility_{window}"] = (
                self.df["total_system_load"]
                .rolling(
                    window=window,
                    min_periods=1
                )
                .std()
            )

            self.df[f"net_intake_volatility_{window}"] = (
                self.df["net_intake"]
                .rolling(
                    window=window,
                    min_periods=1
                )
                .std()
            )

        # First rows may contain NaN because
        # standard deviation requires more observations
        self.df.fillna(0, inplace=True)

        print("Volatility indicators created.")


    # ------------------------------------------------
    # Time-Based Features
    # ------------------------------------------------
    def create_time_features(self):

        self.df["day_of_week"] = (
            self.df["Date"]
            .dt.dayofweek
        )

        self.df["month"] = (
            self.df["Date"]
            .dt.month
        )

        self.df["quarter"] = (
            self.df["Date"]
            .dt.quarter
        )

        self.df["year"] = (
            self.df["Date"]
            .dt.year
        )

        self.df["is_weekend"] = (
            self.df["day_of_week"]
            .isin([5, 6])
            .astype(int)
        )

        print("Time features created.")


    # ------------------------------------------------
    # Final Validation
    # ------------------------------------------------
    def validate_features(self):

        missing_values = self.df.isnull().sum()

        if missing_values.sum() > 0:

            raise ValueError(
                f"Missing values found:\n{missing_values}"
            )

        duplicate_dates = (
            self.df["Date"]
            .duplicated()
            .sum()
        )

        if duplicate_dates > 0:

            raise ValueError(
                "Duplicate dates found."
            )

        print("Feature validation completed.")


    # ------------------------------------------------
    # Save Final Dataset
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
            f"Final ML dataset saved at:\n{self.output_path}"
        )


    # ------------------------------------------------
    # Execute Full Pipeline
    # ------------------------------------------------
    def run(self):

        print(
            "\n========== FEATURE ENGINEERING STARTED =========="
        )

        self.load_data()

        self.create_capacity_metrics()

        self.create_growth_features()

        self.create_rolling_averages()

        self.create_volatility_features()

        self.create_time_features()

        self.validate_features()

        self.save_data()

        print(
            "\n========== FEATURE ENGINEERING COMPLETED =========="
        )

        print("\nFinal Dataset Information:")
        print(self.df.info())

        print("\nFirst 5 Records:")
        print(self.df.head())

        return self.df


# ------------------------------------------------
# Main Execution
# ------------------------------------------------

if __name__ == "__main__":

    engineer = FeatureEngineering()

    final_dataset = engineer.run()