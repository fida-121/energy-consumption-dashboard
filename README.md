# ⚡ Appliances Energy Prediction Dashboard

An end-to-end Data Science project that analyzes household energy consumption and provides machine learning-based predictions through an interactive Streamlit dashboard.

This project was developed as part of the **Data Science and Analytics (MCT-341L)** course using the **Appliances Energy Prediction Dataset** from the UCI Machine Learning Repository.

---

## 📌 Project Overview

The objective of this project is to explore household sensor data, identify patterns affecting appliance energy usage, and develop machine learning models capable of predicting:

1. Appliance Energy Consumption (Regression)
2. Energy Usage Category (Classification)

The project follows a complete data science workflow including:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Machine Learning Model Development
- Model Evaluation
- Clustering Analysis
- Interactive Dashboard Deployment

---

## 📂 Repository Structure

```text
.
├── README.md
├── notebook/
│   ├── FinalProject-2023-MC-15_MC-42.ipynb
│   └── energydata_complete.csv
│
└── dashboard/
    ├── app.py
    ├── requirements.txt
    ├── data/
    │   └── cleaned_data.csv
    └── models/
        ├── regression_model.pkl
        ├── classification_model.pkl
        └── scaler.pkl