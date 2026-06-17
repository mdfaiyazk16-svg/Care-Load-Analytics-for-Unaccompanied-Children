"""
Model Training Module

Project:
System Capacity & Care Load Analytics for
Unaccompanied Children (UAC)

Purpose:
Train machine learning models to predict
future total system care load.

No Data Leakage:
- Chronological train-test split
- No shuffling
- No future information used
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


class ModelTraining:

    def __init__(
        self,
        input_path="data/processed/final_ml_dataset.csv",
        model_path="models/best_model.pkl",
        metrics_path="models/model_metrics.json"
    ):

        self.input_path = input_path
        self.model_path = model_path
        self.metrics_path = metrics_path

        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None


    # ------------------------------------------------
    # Load Dataset
    # ------------------------------------------------
    def load_data(self):

        self.df = pd.read_csv(
            self.input_path,
            parse_dates=["Date"]
        )

        self.df = self.df.sort_values(
            "Date"
        ).reset_index(drop=True)

        print(
            f"Dataset loaded: {self.df.shape}"
        )


    # ------------------------------------------------
    # Prepare Features
    # ------------------------------------------------
    def prepare_features(self):

        target = "total_system_load"


        remove_columns = [
            "Date",
            target
        ]


        X = self.df.drop(
            columns=remove_columns
        )

        y = self.df[target]


        split_index = int(
            len(self.df) * 0.80
        )


        self.X_train = X.iloc[:split_index]
        self.X_test = X.iloc[split_index:]

        self.y_train = y.iloc[:split_index]
        self.y_test = y.iloc[split_index:]


        print(
            f"Training records: {len(self.X_train)}"
        )

        print(
            f"Testing records: {len(self.X_test)}"
        )


    # ------------------------------------------------
    # Evaluate Model
    # ------------------------------------------------
    def evaluate_model(
        self,
        model,
        name
    ):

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


        results = {
            "Model": name,
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2 Score": float(r2)
        }


        print("\n------------------------")
        print(f"Model: {name}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2 Score: {r2:.4f}")


        return results


    # ------------------------------------------------
    # Train Models
    # ------------------------------------------------
    def train_models(self):

        models = {

            "Random Forest":
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=10,
                    random_state=42
                ),

            "Gradient Boosting":
                GradientBoostingRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=5,
                    random_state=42
                )
        }


        results = []

        best_rmse = float("inf")
        best_model = None
        best_name = None


        for name, model in models.items():

            print(
                f"\nTraining {name}..."
            )

            model.fit(
                self.X_train,
                self.y_train
            )


            metrics = self.evaluate_model(
                model,
                name
            )


            results.append(
                metrics
            )


            if metrics["RMSE"] < best_rmse:

                best_rmse = metrics["RMSE"]

                best_model = model

                best_name = name


        self.best_model = best_model

        self.metrics = {
            "Best Model": best_name,
            "Results": results
        }


        print(
            f"\nBest model selected: {best_name}"
        )


    # ------------------------------------------------
    # Save Model
    # ------------------------------------------------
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
            "\nModel saved successfully."
        )

        print(
            f"Model path: {self.model_path}"
        )

        print(
            f"Metrics path: {self.metrics_path}"
        )


    # ------------------------------------------------
    # Complete Pipeline
    # ------------------------------------------------
    def run(self):

        print(
            "\n========== MODEL TRAINING STARTED =========="
        )

        self.load_data()

        self.prepare_features()

        self.train_models()

        self.save_outputs()

        print(
            "\n========== MODEL TRAINING COMPLETED =========="
        )


# ------------------------------------------------
# Main Execution
# ------------------------------------------------

if __name__ == "__main__":

    trainer = ModelTraining()

    trainer.run()