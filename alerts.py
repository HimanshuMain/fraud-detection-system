import os
import time
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap


IMAGE_FOLDER = "flagged_alerts/images"
DATA_FOLDER = "flagged_alerts/data"

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)


def make_shap_plot(explainer, transaction):
    shap_values = explainer(transaction)

    fig, ax = plt.subplots(figsize=(6, 4))

    shap.plots.waterfall(
        shap_values[0],
        show=False,
        max_display=8
    )

    plt.title("Why was this blocked?")
    plt.tight_layout()

    return fig


def save_alert(transaction, fig):
    alert_id = int(time.time() * 1000)

    image_path = f"{IMAGE_FOLDER}/alert_{alert_id}_shap.png"
    data_path = f"{DATA_FOLDER}/alert_{alert_id}_data.csv"

    fig.savefig(image_path, bbox_inches="tight")
    transaction.to_csv(data_path, index=False)


def show_history(history_container):
    with history_container.container():
        files = [
            file for file in os.listdir(IMAGE_FOLDER)
            if file.endswith("_shap.png")
        ]

        if not files:
            st.info(
                "No alerts saved yet. Run the live feed to capture blocked transactions."
            )
            return

        for file in sorted(files, reverse=True):
            alert_id = file.replace("_shap.png", "").replace("alert_", "")

            with st.expander(
                f"Incident Report: Alert ID {alert_id}"
            ):
                col1, col2 = st.columns([1, 1.5])

                with col1:
                    st.image(
                        f"{IMAGE_FOLDER}/{file}"
                    )

                with col2:
                    data_file = (
                        f"{DATA_FOLDER}/alert_{alert_id}_data.csv"
                    )

                    try:
                        saved_data = pd.read_csv(data_file)
                        st.dataframe(
                            saved_data,
                            use_container_width=True
                        )
                    except FileNotFoundError:
                        st.error("Associated CSV data not found.")


def highlight_blocked(value):
    if isinstance(value, str) and "Blocked" in value:
        return "background-color: rgba(255, 75, 75, 0.2)"

    return ""