import streamlit as st
import pandas as pd
import numpy as np
import random
import time
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from data import load_data, prepare_data
from model import train_model, find_threshold, get_metrics
from alerts import make_shap_plot, save_alert, show_history, highlight_blocked


st.set_page_config(
    page_title="XAI Fraud Command Center",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ XAI Fraud Detection Command Center")

df, loaded = load_data()

if not loaded:
    st.error("creditcard.csv not found. Please add it to the project folder.")
    st.stop()

X_train, X_valid, X_test, y_train, y_valid, y_test = prepare_data(df)

model = train_model(X_train, y_train)
explainer = shap.TreeExplainer(model)

best_threshold = find_threshold(model, X_valid, y_valid)

if "processed" not in st.session_state:
    st.session_state.processed = 0
    st.session_state.caught = 0
    st.session_state.history = pd.DataFrame(
        columns=X_test.columns.tolist() + ["Risk Score", "Status"]
    )


with st.sidebar:
    st.header("⚙️ System Tuning")
    st.markdown("### 🎛️ Model Settings")

    threshold = st.slider(
        "Classification Threshold",
        0.01,
        0.99,
        float(best_threshold),
        0.01,
        help="Higher = fewer false alarms. Lower = catch more fraud."
    )

    st.divider()
    st.markdown("### 🚀 Live Stream Control")

    simulate_live = st.toggle(
        "Initialize Live Feed",
        value=False
    )


tab1, tab2, tab3 = st.tabs(
    [
        "🔴 Live Monitoring Dashboard",
        "📊 Metrics & Global XAI",
        "📁 Tracked Fraud History"
    ]
)


with tab3:
    st.subheader("📁 Tracked Fraud History")
    st.write(
        "Browse previously blocked transactions and their SHAP explanations."
    )

    history_container = st.empty()
    show_history(history_container)


with tab2:
    st.subheader("Historical Model Performance")

    precision, recall = get_metrics(
        model,
        X_test,
        y_test,
        threshold
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Precision Score",
        f"{precision * 100:.2f}%"
    )

    col2.metric(
        "Recall Score",
        f"{recall * 100:.2f}%"
    )

    st.divider()
    st.subheader("Global Feature Impact")

    importances = model.feature_importances_
    top_indices = np.argsort(importances)[-10:]

    top_features = X_test.columns[top_indices]
    top_scores = importances[top_indices]

    chart = go.Figure(
        go.Bar(
            x=top_scores,
            y=top_features,
            orientation="h",
            text=[f"{score:.3f}" for score in top_scores],
            textposition="auto",
            marker=dict(
                color=top_scores,
                colorscale="Reds",
                showscale=False
            )
        )
    )

    chart.update_layout(
        title="Top 10 Most Critical Features",
        xaxis_title="Impact Score",
        yaxis_title="Transaction Data Point",
        height=450,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    st.plotly_chart(chart, use_container_width=True)


with tab1:
    col1, col2, col3 = st.columns(3)

    processed_box = col1.empty()
    fraud_box = col2.empty()
    status_box = col3.empty()

    st.divider()

    chart_col, log_col = st.columns([1.5, 2])

    with chart_col:
        st.subheader("AI Rationale (SHAP)")
        shap_box = st.empty()

        if not simulate_live:
            shap_box.info(
                "Waiting for a blocked transaction to generate explanation..."
            )

    with log_col:
        st.subheader("Live Transaction Log")
        table_box = st.empty()

    if simulate_live:
        fraud_rows = np.where(y_test == 1)[0]
        normal_rows = np.where(y_test == 0)[0]

        demo_rows = []
        normal_pos = 0
        fraud_pos = 0

        while (
            normal_pos < len(normal_rows)
            and fraud_pos < len(fraud_rows)
        ):
            group = []

            for _ in range(9):
                if normal_pos < len(normal_rows):
                    group.append(normal_rows[normal_pos])
                    normal_pos += 1

            group.append(fraud_rows[fraud_pos])
            fraud_pos += 1

            random.shuffle(group)
            demo_rows.extend(group)

        for row_number in demo_rows:
            transaction = X_test.iloc[[row_number]]

            probabilities = model.predict_proba(transaction)[0]
            risk_score = probabilities[1] * 100
            is_fraud = probabilities[1] >= threshold

            st.session_state.processed += 1

            if is_fraud:
                st.session_state.caught += 1
                status = "Blocked 🛑"

                fig = make_shap_plot(
                    explainer,
                    transaction
                )

                shap_box.pyplot(fig)
                save_alert(transaction, fig)
                show_history(history_container)

                plt.close(fig)
            else:
                status = "Approved ✅"

            new_row = transaction.copy()
            new_row["Risk Score"] = f"{risk_score:.1f}%"
            new_row["Status"] = status

            st.session_state.history = pd.concat(
                [
                    new_row,
                    st.session_state.history
                ],
                ignore_index=True
            ).head(8)

            processed_box.metric(
                "Transactions Processed",
                st.session_state.processed
            )

            fraud_box.metric(
                "Fraud Blocked",
                st.session_state.caught
            )

            status_box.metric(
                "System Status",
                "Live 🟢"
            )

            styled_history = st.session_state.history.style.map(
                highlight_blocked,
                subset=["Status"]
            )

            table_box.dataframe(
                styled_history,
                use_container_width=True,
                hide_index=True
            )

            time.sleep(random.uniform(4.0, 5.0))

    elif not st.session_state.history.empty:
        styled_history = st.session_state.history.style.map(
            highlight_blocked,
            subset=["Status"]
        )

        table_box.dataframe(
            styled_history,
            use_container_width=True,
            hide_index=True
        )