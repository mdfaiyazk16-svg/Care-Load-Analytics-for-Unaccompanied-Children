# System Capacity & Care Load Analytics for Unaccompanied Children (UAC)

## Project Overview

This project provides a data-driven healthcare analytics framework to monitor the capacity and care load of the UAC system. It analyzes CBP intake, HHS care, discharges, capacity stress, and future care load forecasting using Machine Learning.

---

## Objectives

* Analyze daily UAC care system load.
* Monitor CBP and HHS capacity utilization.
* Identify intake pressure and backlog accumulation.
* Detect abnormal capacity stress periods.
* Forecast future system load for better resource planning.

---

## Dataset Information

The dataset contains daily UAC records (2023–2025) with 720 records and 6 columns.

Features:

* Date
* Children apprehended and placed in CBP custody
* Children in CBP custody
* Children transferred out of CBP custody
* Children in HHS Care
* Children discharged from HHS Care

---

## Project Workflow

Raw Dataset
↓
Data Preprocessing
↓
Feature Engineering
↓
Anomaly Detection
↓
Exploratory Data Analysis (EDA)
↓
Time-Series Model Training
↓
Future Forecasting
↓
Visualization & Streamlit Dashboard

---

## Technologies Used

* Python
* Pandas & NumPy
* Scikit-learn
* Matplotlib & Plotly
* Streamlit
* Joblib

---

## Machine Learning Approach

* Time-series forecasting using lag-based features.
* Chronological train-test split.
* Random Forest and Gradient Boosting models.
* Leakage-free forecasting methodology.

---

## Dashboard Features

* System load overview
* CBP vs HHS care comparison
* Net intake and backlog monitoring
* Capacity stress analysis
* KPI summary cards
* 30-day future care load forecasting
* Downloadable reports

---

## Project Structure

Care_Load/

* data/

  * raw/
  * processed/
* src/

  * data_preprocessing.py
  * feature_engineering.py
  * anomaly_detection.py
  * time_series_model_training.py
  * forecasting.py
  * visualization.py
* models/
* outputs/
* notebooks/
* app.py
* main.py
* requirements.txt

---

## Installation

Install required libraries:

pip install -r requirements.txt

Run complete pipeline:

python main.py

Launch Streamlit dashboard:

streamlit run app.py

---

## Project Outcome

The system provides healthcare capacity insights, identifies periods of operational stress, and supports future planning through machine learning-based forecasting.


### Streamlit deploy link
https://system-care-load-analytics-for-unaccompanied-children.streamlit.app/