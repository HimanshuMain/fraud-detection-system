import streamlit as st
import xgboost as xgb
from sklearn.metrics import precision_score, recall_score, f1_score


@st.cache_resource
def train_model(X_train, y_train):
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=5,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss"
    )

    model.fit(X_train, y_train)

    return model


def find_threshold(model, X_valid, y_valid):
    probabilities = model.predict_proba(X_valid)[:, 1]

    good_threshold = None
    best_f1 = -1

    best_threshold = 0.50
    best_balance = -1

    for i in range(10, 91):
        threshold = i / 100
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_valid,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_valid,
            predictions,
            zero_division=0
        )

        balance = min(precision, recall)

        if balance > best_balance:
            best_balance = balance
            best_threshold = threshold

        if precision >= 0.85 and recall >= 0.85:
            f1 = f1_score(
                y_valid,
                predictions,
                zero_division=0
            )

            if f1 > best_f1:
                best_f1 = f1
                good_threshold = threshold

    if good_threshold is not None:
        return good_threshold

    return best_threshold


def get_metrics(model, X_test, y_test, threshold):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    return precision, recall