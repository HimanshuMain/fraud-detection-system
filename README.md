# 🛡️ XAI Fraud Detection Command Center

A near real-time, production-grade fraud detection system built with Python, Streamlit, and XGBoost. This application processes a live stream of credit card transactions, identifies fraudulent activity using a highly tuned gradient-boosting model, and generates Explainable AI (XAI) reports using SHAP.

Developed as a capstone project during a Data Science internship at Pratinik INFOTECH.

## 🚀 Key Features

- **Live Feed Simulation:** Simulates an active transaction stream with realistic network delays, seamlessly processing regular and fraudulent data.
- **Extreme Imbalance Handling:** Bypasses synthetic data generation (like SMOTE) to maintain data integrity. Instead, it utilizes XGBoost configured with `scale_pos_weight` to mathematically penalize the model for missing actual threats, achieving high Precision and Recall.
- **Explainable AI (SHAP):** Replaces the traditional "black box" approach. When a transaction is blocked, the system dynamically generates SHAP Waterfall charts to mathematically prove exactly which features triggered the alert.
- **Interactive Threshold Tuning:** Features a UI slider allowing analysts to adjust the classification sensitivity on the fly.
- **Automated Archiving Architecture:** Automatically intercepts blocked transactions, saves the raw CSV data, and exports the SHAP `.png` visualizations to a structured local `flagged_alerts/` directory for historical auditing.

## 🛠️ Technology Stack

- **Frontend:** Streamlit, Plotly
- **Machine Learning:** XGBoost, Scikit-Learn
- **Explainability:** SHAP, Matplotlib
- **Data Manipulation:** Pandas, NumPy

Dataset not included due to GitHub size limits.

Download from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
