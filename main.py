"""
Main Pipeline Execution File

Project:
System Capacity & Care Load Analytics for
Unaccompanied Children (UAC)

Purpose:
Execute the complete healthcare capacity
analytics pipeline.
"""

import sys
import traceback
from pathlib import Path


# ------------------------------------------------
# Add src folder to Python path
# ------------------------------------------------

project_root = Path(__file__).parent
src_path = project_root / "src"

if str(src_path) not in sys.path:
    sys.path.append(str(src_path))


# ------------------------------------------------
# Import project modules
# ------------------------------------------------

try:
    from src.data_preprocessing import DataPreprocessing
    from src.feature_engineering import FeatureEngineering
    from src.anomaly_detection import AnomalyDetection
    from src.time_series_model_training import TimeSeriesModelTraining
    from src.forecasting import Forecasting
    from src.visualization import Visualization

except Exception as error:

    print("\nERROR: Unable to import project modules")
    print(error)

    sys.exit(1)


class UACCareLoadPipeline:
    """
    Complete UAC Analytics Pipeline
    """

    def __init__(self):

        self.steps = [
            (
                "Data Preprocessing",
                DataPreprocessing
            ),
            (
                "Feature Engineering",
                FeatureEngineering
            ),
            (
                "Anomaly Detection",
                AnomalyDetection
            ),
            (
                "Time-Series Model Training",
                TimeSeriesModelTraining
            ),
            (
                "Forecasting",
                Forecasting
            ),
            (
                "Visualization",
                Visualization
            )
        ]


    # ---------------------------------------------
    # Run all pipeline modules
    # ---------------------------------------------

    def run(self):

        print("\n" + "=" * 60)
        print("UAC SYSTEM CAPACITY & CARE LOAD ANALYTICS")
        print("COMPLETE MACHINE LEARNING PIPELINE")
        print("=" * 60)


        for step_number, (name, module) in enumerate(
            self.steps,
            start=1
        ):

            print("\n" + "-" * 60)
            print(
                f"STEP {step_number}: {name}"
            )
            print("-" * 60)


            try:

                process = module()

                process.run()


                print(
                    f"\n✓ {name} completed successfully"
                )


            except Exception as error:

                print(
                    f"\n✗ {name} failed"
                )

                print(
                    f"Error: {error}"
                )

                print(
                    "\nDetailed traceback:"
                )

                traceback.print_exc()

                print(
                    "\nPipeline execution stopped."
                )

                sys.exit(1)


        print("\n" + "=" * 60)
        print("ALL PIPELINE STEPS COMPLETED SUCCESSFULLY")
        print("=" * 60)

        print(
            """
Generated Files:

data/processed/
    cleaned_data.csv
    final_ml_dataset.csv
    anomaly_report.csv
    forecast_results.csv

models/
    forecast_model.pkl
    forecast_model_metrics.json

outputs/plots/
    system_load_trend.png
    cbp_vs_hhs_comparison.png
    net_intake_trend.png
    backlog_trend.png
    rolling_capacity_trend.png
    system_load_volatility.png
    anomaly_distribution.png
    forecast_plot.png
"""
        )


# ------------------------------------------------
# Main Execution
# ------------------------------------------------

if __name__ == "__main__":

    pipeline = UACCareLoadPipeline()

    pipeline.run()