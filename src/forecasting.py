"""
Forecasting Module

Project:
System Capacity & Care Load Analytics for
Unaccompanied Children (UAC)

Purpose:
Forecast future Total System Load using
a trained time-series machine learning model.

Outputs:
data/processed/forecast_results.csv
"""

import os
import joblib
import pandas as pd
import numpy as np
from datetime import timedelta


class Forecasting:

    def __init__(
        self,
        data_path="data/processed/final_ml_dataset.csv",
        model_path="models/forecast_model.pkl",
        output_path="data/processed/forecast_results.csv",
        forecast_days=30
    ):

        self.data_path = data_path
        self.model_path = model_path
        self.output_path = output_path
        self.forecast_days = forecast_days


    # --------------------------------------------------
    # Load data and trained model
    # --------------------------------------------------
    def load_resources(self):

        self.df = pd.read_csv(
            self.data_path,
            parse_dates=["Date"]
        )

        self.df.sort_values(
            "Date",
            inplace=True
        )

        self.df.reset_index(
            drop=True,
            inplace=True
        )

        self.model = joblib.load(
            self.model_path
        )

        print("Historical data loaded.")
        print("Forecast model loaded.")


    # --------------------------------------------------
    # Create future forecast
    # --------------------------------------------------
    def generate_forecast(self):

        history = (
            self.df["total_system_load"]
            .tolist()
        )

        net_intake_history = (
            self.df["net_intake"]
            .tolist()
        )

        future_dates = []
        predictions = []

        last_date = self.df["Date"].iloc[-1]


        for i in range(self.forecast_days):

            future_date = last_date + timedelta(days=i + 1)


            # Lag features
            system_load_lag_1 = history[-1]
            system_load_lag_7 = history[-7]


            # Net intake history
            net_intake_lag_1 = net_intake_history[-1]
            net_intake_lag_7 = net_intake_history[-7]


            # Rolling historical statistics
            system_load_mean_7 = np.mean(
                history[-7:]
            )

            system_load_mean_14 = np.mean(
                history[-14:]
            )

            system_load_std_7 = np.std(
                history[-7:]
            )


            # Calendar features
            day_of_week = future_date.dayofweek
            month = future_date.month
            quarter = (
                (future_date.month - 1) // 3
            ) + 1


            feature_vector = pd.DataFrame(
                [[
                    system_load_lag_1,
                    system_load_lag_7,
                    net_intake_lag_1,
                    net_intake_lag_7,
                    system_load_mean_7,
                    system_load_mean_14,
                    system_load_std_7,
                    day_of_week,
                    month,
                    quarter
                ]],
                columns=[
                    "system_load_lag_1",
                    "system_load_lag_7",
                    "net_intake_lag_1",
                    "net_intake_lag_7",
                    "system_load_mean_7",
                    "system_load_mean_14",
                    "system_load_std_7",
                    "day_of_week",
                    "month",
                    "quarter"
                ]
            )


            prediction = (
                self.model.predict(
                    feature_vector
                )[0]
            )


            # Avoid impossible negative values
            prediction = max(
                0,
                prediction
            )


            # Save prediction
            predictions.append(
                prediction
            )

            future_dates.append(
                future_date
            )


            # Update history for next step
            history.append(
                prediction
            )

            # Future net intake is unknown.
            # Use last known value as baseline.
            net_intake_history.append(
                net_intake_history[-1]
            )


        self.forecast_df = pd.DataFrame(
            {
                "Date": future_dates,
                "forecast_total_system_load":
                np.round(
                    predictions,
                    0
                ).astype(int)
            }
        )


        print(
            f"{self.forecast_days}-day forecast generated."
        )


    # --------------------------------------------------
    # Capacity pressure classification
    # --------------------------------------------------
    def classify_pressure(self):

        historical_max = (
            self.df["total_system_load"]
            .max()
        )


        conditions = [
            self.forecast_df[
                "forecast_total_system_load"
            ] < historical_max * 0.70,

            self.forecast_df[
                "forecast_total_system_load"
            ] < historical_max * 0.90,

            self.forecast_df[
                "forecast_total_system_load"
            ] >= historical_max * 0.90
        ]


        labels = [
            "Low",
            "Moderate",
            "High"
        ]


        self.forecast_df[
            "capacity_pressure"
        ] = np.select(
            conditions,
            labels,
            default="Unknown"
        )


        print(
            "Capacity pressure levels created."
        )


    # --------------------------------------------------
    # Save results
    # --------------------------------------------------
    def save_forecast(self):

        os.makedirs(
            os.path.dirname(
                self.output_path
            ),
            exist_ok=True
        )


        self.forecast_df.to_csv(
            self.output_path,
            index=False
        )


        print(
            "Forecast results saved to:"
        )

        print(
            self.output_path
        )


    # --------------------------------------------------
    # Complete forecasting pipeline
    # --------------------------------------------------
    def run(self):

        print(
            "\n========== FORECASTING STARTED =========="
        )

        self.load_resources()

        self.generate_forecast()

        self.classify_pressure()

        self.save_forecast()

        print(
            "\n========== FORECASTING COMPLETED =========="
        )

        print(
            "\nForecast Preview:"
        )

        print(
            self.forecast_df.head()
        )

        return self.forecast_df


# --------------------------------------------------
# Main Execution
# --------------------------------------------------

if __name__ == "__main__":

    forecaster = Forecasting(
        forecast_days=30
    )

    forecast_results = forecaster.run()