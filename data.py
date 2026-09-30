import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


@st.cache_data
def load_data():
    try:
        return pd.read_csv("creditcard.csv"), True
    except FileNotFoundError:
        return pd.DataFrame(), False


def prepare_data(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    scaler = RobustScaler()
    scaler.fit(X_train[["Amount", "Time"]])

    X_train = add_scaled_columns(X_train, scaler)
    X_valid = add_scaled_columns(X_valid, scaler)
    X_test = add_scaled_columns(X_test, scaler)

    return X_train, X_valid, X_test, y_train, y_valid, y_test


def add_scaled_columns(X, scaler):
    X = X.copy()

    scaled_values = scaler.transform(X[["Amount", "Time"]])

    X["scaled_amount"] = scaled_values[:, 0]
    X["scaled_time"] = scaled_values[:, 1]

    X = X.drop(["Amount", "Time"], axis=1)

    columns = (
        ["scaled_amount", "scaled_time"]
        + [
            col for col in X.columns
            if col not in ["scaled_amount", "scaled_time"]
        ]
    )

    return X[columns]