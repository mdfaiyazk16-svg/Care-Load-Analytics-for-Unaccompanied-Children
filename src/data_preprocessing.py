"""
Data Preprocessing Module

Project:
System Capacity & Care Load Analytics for Unaccompanied Children (UAC)

Purpose:
- Load raw UAC dataset
- Standardize column names
- Clean numeric values
- Validate data quality
- Convert dates
- Sort chronological order
- Save cleaned data

No Data Leakage:
- No future information is used
- No train-test split is performed
- No scaling or normalization is applied
"""

import os
import pandas as pd


class DataPreprocessing:

    def __init__(
        self,
        input_path="data/raw/HHS_Unaccompanied_Alien_Children_Program.csv",
        output_path="data/processed/cleaned_data.csv"
    ):

        self.input_path = input_path
        self.output_path = output_path
        self.df = None


    # -------------------------------------------------
    # Load Dataset
    # -------------------------------------------------
    def load_data(self):

        try:
            self.df = pd.read_csv(self.input_path)

            print("\nDataset loaded successfully.")
            print(f"Dataset shape: {self.df.shape}")

            print("\nOriginal Columns:")
            for col in self.df.columns:
                print(repr(col))

        except Exception as e:
            raise Exception(
                f"Failed to load dataset: {e}"
            )


    # -------------------------------------------------
    # Rename Columns
    # -------------------------------------------------
    def rename_columns(self):

        # Remove extra spaces
        self.df.columns = self.df.columns.str.strip()

        column_mapping = {

            "Date":
                "Date",

            "Children apprehended and placed in CBP custody*":
                "cbp_intake",

            "Children apprehended and placed in CBP custody":
                "cbp_intake",

            "Children in CBP custody":
                "cbp_custody",

            "Children transferred out of CBP custody":
                "cbp_transfer",

            "Children in HHS Care":
                "hhs_care",

            "Children discharged from HHS Care":
                "hhs_discharge"
        }

        self.df.rename(
            columns=column_mapping,
            inplace=True
        )

        required_columns = [
            "Date",
            "cbp_intake",
            "cbp_custody",
            "cbp_transfer",
            "hhs_care",
            "hhs_discharge"
        ]

        missing = [
            col for col in required_columns
            if col not in self.df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns after renaming: {missing}"
            )

        print("\nColumns renamed successfully.")
        print(self.df.columns.tolist())


    # -------------------------------------------------
    # Convert Date
    # -------------------------------------------------
    def process_date(self):

        self.df["Date"] = pd.to_datetime(
            self.df["Date"],
            errors="coerce"
        )

        invalid_dates = self.df["Date"].isna().sum()

        if invalid_dates > 0:
            raise ValueError(
                f"{invalid_dates} invalid dates found."
            )

        print("\nDate converted successfully.")


    # -------------------------------------------------
    # Clean Numeric Columns
    # -------------------------------------------------
    def clean_numeric_columns(self):

        numeric_columns = [
            "cbp_intake",
            "cbp_custody",
            "cbp_transfer",
            "hhs_care",
            "hhs_discharge"
        ]

        for column in numeric_columns:

            self.df[column] = (
                self.df[column]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )

            self.df[column] = pd.to_numeric(
                self.df[column],
                errors="coerce"
            )

        missing_values = (
            self.df[numeric_columns]
            .isna()
            .sum()
        )

        if missing_values.sum() > 0:

            raise ValueError(
                "Invalid numeric values found:\n"
                f"{missing_values}"
            )

        # Use integer type because children counts
        # cannot be decimals
        self.df[numeric_columns] = (
            self.df[numeric_columns]
            .astype(int)
        )

        print(
            "\nNumeric columns cleaned successfully."
        )


    # -------------------------------------------------
    # Remove Duplicate Dates
    # -------------------------------------------------
    def remove_duplicates(self):

        before = len(self.df)

        self.df = (
            self.df
            .drop_duplicates(
                subset="Date",
                keep="first"
            )
        )

        after = len(self.df)

        print(
            f"\nDuplicate dates removed: {before - after}"
        )


    # -------------------------------------------------
    # Data Validation
    # -------------------------------------------------
    def validate_data(self):

        numeric_columns = [
            "cbp_intake",
            "cbp_custody",
            "cbp_transfer",
            "hhs_care",
            "hhs_discharge"
        ]

        # Check negative values
        negative_count = (
            self.df[numeric_columns] < 0
        ).sum().sum()

        if negative_count > 0:
            raise ValueError(
                "Negative values detected."
            )

        print(
            "\nData validation completed."
        )


    # -------------------------------------------------
    # Sort Data Chronologically
    # -------------------------------------------------
    def sort_data(self):

        self.df = (
            self.df
            .sort_values(
                by="Date",
                ascending=True
            )
            .reset_index(drop=True)
        )

        print(
            "\nDataset sorted chronologically."
        )


    # -------------------------------------------------
    # Save Clean Data
    # -------------------------------------------------
    def save_data(self):

        folder = os.path.dirname(
            self.output_path
        )

        os.makedirs(
            folder,
            exist_ok=True
        )

        self.df.to_csv(
            self.output_path,
            index=False
        )

        print(
            f"\nCleaned data saved at:\n{self.output_path}"
        )


    # -------------------------------------------------
    # Execute Full Pipeline
    # -------------------------------------------------
    def run(self):

        print(
            "\n========== DATA PREPROCESSING STARTED =========="
        )

        self.load_data()

        self.rename_columns()

        self.process_date()

        self.clean_numeric_columns()

        self.remove_duplicates()

        self.validate_data()

        self.sort_data()

        self.save_data()

        print(
            "\n========== DATA PREPROCESSING COMPLETED =========="
        )

        print("\nFinal Dataset Information:")
        print(self.df.info())

        print("\nFirst 5 Rows:")
        print(self.df.head())

        return self.df


# -------------------------------------------------
# Main Execution
# -------------------------------------------------

if __name__ == "__main__":

    processor = DataPreprocessing()

    cleaned_dataset = processor.run()