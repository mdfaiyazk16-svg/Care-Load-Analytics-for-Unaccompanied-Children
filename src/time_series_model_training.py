"""
Time-Series Model Training Module

Project:
System Capacity & Care Load Analytics for Unaccompanied Children (UAC)

Purpose:
Train leakage-free machine learning models for
future system capacity forecasting.

Output:
- models/forecast_model.pkl
- models/forecast_model_metrics.json
"""

import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class TimeSeriesModelTraining:

    def __init__(
        self,
        input_path="data/processed/final_ml_dataset.csv",
        model_path="models/forecast_model.pkl",
        metrics_path="models/forecast_model_metrics.json"
    ):

        self.input_path = input_path
        self.model_path = model_path
        self.metrics_path = metrics_path

        self.df = None
        self.feature_columns = None


    # -----------------------------------------
    # Load Dataset
    # -----------------------------------------
    def load_data(self):

        self.df = pd.read_csv(
            self.input_path,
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

        print(
            f"Dataset loaded successfully: {self.df.shape}"
        )


    # -----------------------------------------
    # Create Leakage-Free Features
    # -----------------------------------------
    def create_time_series_features(self):

        # Previous system load values
        self.df["system_load_lag_1"] = (
            self.df["total_system_load"]
            .shift(1)
        )

        self.df["system_load_lag_7"] = (
            self.df["total_system_load"]
            .shift(7)
        )


        # Previous net intake values
        self.df["net_intake_lag_1"] = (
            self.df["net_intake"]
            .shift(1)
        )

        self.df["net_intake_lag_7"] = (
            self.df["net_intake"]
            .shift(7)
        )


        # Historical rolling statistics
        self.df["system_load_mean_7"] = (
            self.df["total_system_load"]
            .shift(1)
            .rolling(
                window=7,
                min_periods=7
            )
            .mean()
        )


        self.df["system_load_mean_14"] = (
            self.df["total_system_load"]
            .shift(1)
            .rolling(
                window=14,
                min_periods=14
            )
            .mean()
        )


        self.df["system_load_std_7"] = (
            self.df["total_system_load"]
            .shift(1)
            .rolling(
                window=7,
                min_periods=7
            )
            .std()
        )


        # Calendar features
        self.df["day_of_week"] = (
            self.df["Date"].dt.dayofweek
        )

        self.df["month"] = (
            self.df["Date"].dt.month
        )

        self.df["quarter"] = (
            self.df["Date"].dt.quarter
        )


        # Remove rows without enough history
        self.df.dropna(
            inplace=True
        )

        self.df.reset_index(
            drop=True,
            inplace=True
        )

        print(
            f"Time-series features created. Final shape: {self.df.shape}"
        )


    # -----------------------------------------
    # Prepare Training Data
    # -----------------------------------------
    def prepare_training_data(self):

        self.feature_columns = [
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


        X = self.df[self.feature_columns]

        y = self.df["total_system_load"]


        split_index = int(
            len(self.df) * 0.80
        )


        self.X_train = X.iloc[:split_index]
        self.X_test = X.iloc[split_index:]

        self.y_train = y.iloc[:split_index]
        self.y_test = y.iloc[split_index:]


        print(
            f"Training samples: {len(self.X_train)}"
        )

        print(
            f"Testing samples: {len(self.X_test)}"
        )


    # -----------------------------------------
    # Train and Select Best Model
    # -----------------------------------------
    def train_models(self):

        models = {
            "Random Forest":
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=12,
                    random_state=42
                ),

            "Gradient Boosting":
                GradientBoostingRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=5,
                    random_state=42
                )
        }


        results = []

        best_model = None
        best_rmse = float("inf")


        for name, model in models.items():

            print(
                f"\nTraining {name}..."
            )

            model.fit(
                self.X_train,
                self.y_train
            )


            predictions = model.predict(
                self.X_test
            )


            mae = mean_absolute_error(
                self.y_test,
                predictions
            )


            rmse = np.sqrt(
                mean_squared_error(
                    self.y_test,
                    predictions
                )
            )


            r2 = r2_score(
                self.y_test,
                predictions
            )


            print(
                f"{name} -> MAE: {mae:.2f}, "
                f"RMSE: {rmse:.2f}, R2: {r2:.4f}"
            )


            results.append({
                "Model": name,
                "MAE": float(mae),
                "RMSE": float(rmse),
                "R2": float(r2)
            })


            if rmse < best_rmse:

                best_rmse = rmse
                best_model = model
                best_name = name


        self.best_model = best_model


        self.metrics = {
            "Best Model": best_name,
            "Features": self.feature_columns,
            "Results": results
        }


        print(
            f"\nBest model selected: {best_name}"
        )


    # -----------------------------------------
    # Save Model and Metrics
    # -----------------------------------------
    def save_outputs(self):

        os.makedirs(
            "models",
            exist_ok=True
        )


        joblib.dump(
            self.best_model,
            self.model_path
        )


        with open(
            self.metrics_path,
            "w"
        ) as file:

            json.dump(
                self.metrics,
                file,
                indent=4
            )


        print(
            "\nModel and metrics saved successfully."
        )


    # -----------------------------------------
    # Execute Complete Pipeline
    # -----------------------------------------
    def run(self):

        print(
            "\n========== TIME SERIES MODEL TRAINING STARTED =========="
        )

        self.load_data()

        self.create_time_series_features()

        self.prepare_training_data()

        self.train_models()

        self.save_outputs()


        print(
            "\n========== TIME SERIES MODEL TRAINING COMPLETED =========="
        )


# -----------------------------------------
# Main Execution
# -----------------------------------------

if __name__ == "__main__":

    trainer = TimeSeriesModelTraining()

    trainer.run()