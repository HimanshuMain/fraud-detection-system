import streamlit as st
import pandas as pd
import numpy as np
import time
import random
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score
from sklearn.preprocessing import RobustScaler
import warnings

warnings.filterwarnings('ignore')


IMG_DIR = "flagged_alerts/images"
DATA_DIR = "flagged_alerts/data"
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# PAGE CONFIG
st.set_page_config(page_title="XAI Fraud Command Center", page_icon="🛡️", layout="wide")

st.title("🛡️ XAI Fraud Detection Command Center")

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('creditcard.csv')
        
        scaler = RobustScaler()
        df['scaled_amount'] = scaler.fit_transform(df[['Amount']])
        df['scaled_time'] = scaler.fit_transform(df[['Time']])
        df = df.drop(['Time', 'Amount'], axis=1)
        
        cols = ['scaled_amount', 'scaled_time'] + [c for c in df.columns if c not in ['scaled_amount', 'scaled_time', 'Class']] + ['Class']
        return df[cols], True
        
    except FileNotFoundError:
        st.error("creditcard.csv not found. Please add it to the directory.")
        return pd.DataFrame(), False

df, is_loaded = load_data()

@st.cache_resource
def train_xgb(df):
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=25, 
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    return model, X_test, y_test, X

if is_loaded:
    model, X_test, y_test, X_full = train_xgb(df)
    explainer = shap.TreeExplainer(model)

    with st.sidebar:
        st.header("⚙️ System Tuning")
        st.markdown("### 🎛️ Model Settings")
        threshold = st.slider(
            "Classification Threshold", 
            min_value=0.01, max_value=0.99, value=0.50, step=0.01,
            help="Higher = fewer false alarms. Lower = catch more fraud."
        )


    st.divider()
    st.markdown("### 🚀 Live Stream Control")
    simulate_live = st.toggle("Initialize Live Feed", value=False)
    st.divider()

    # ==========================================================
    # UI TABS
    # ==========================================================
    tab1, tab2, tab3 = st.tabs(["🔴 Live Monitoring Dashboard", "📊 Metrics & Global XAI", "📁 Tracked Fraud History"])

    # ----------------------------------------------------------
    # TAB 2: Static Metrics (Rendered first so it's always ready)
    # ----------------------------------------------------------
    with tab2:
        st.subheader("Historical Model Performance")
        
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        
        m1, m2 = st.columns(2)
        m1.metric("Precision Score", f"{precision * 100:.2f}%")
        m2.metric("Recall Score", f"{recall * 100:.2f}%")
        
        st.divider()
        st.subheader("Global Feature Impact")
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]
        top_features = X_test.columns[indices]
        top_scores = importances[indices]
        
        fig_features = go.Figure(go.Bar(
            x=top_scores,
            y=top_features,
            orientation='h',
            text=[f"{score:.3f}" for score in top_scores],
            textposition='auto',
            marker=dict(
                color=top_scores,
                colorscale='Reds', 
                showscale=False 
            )
        ))
        
        fig_features.update_layout(
            title="Top 10 Most Critical Features",
            xaxis_title="Impact Score",
            yaxis_title="Transaction Data Point",
            height=450,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_features, use_container_width=True)

    # ----------------------------------------------------------
    # TAB 3: Dynamic History (Using a container to update instantly)
    # ----------------------------------------------------------
    with tab3:
        st.subheader("📁 Tracked Fraud History")
        st.markdown("Browse previously blocked transactions and their corresponding SHAP explanations.")
        history_container = st.empty() # Placeholder that we will update live

    def update_history_tab():
        """Reads the local folders and instantly pushes updates to Tab 3"""
        with history_container.container():
            if os.path.exists(IMG_DIR) and os.path.exists(DATA_DIR):
                alert_files = [f for f in os.listdir(IMG_DIR) if f.endswith("_shap.png")]
                
                if alert_files:
                    for file in sorted(alert_files, reverse=True):
                        alert_id = file.replace("_shap.png", "").replace("alert_", "")
                        
                        with st.expander(f"Incident Report: Alert ID {alert_id}"):
                            c1, c2 = st.columns([1, 1.5])
                            with c1:
                                st.image(f"{IMG_DIR}/{file}")
                            with c2:
                                try:
                                    df_saved = pd.read_csv(f"{DATA_DIR}/alert_{alert_id}_data.csv")
                                    st.dataframe(df_saved, use_container_width=True)
                                except Exception:
                                    st.error("Associated CSV data not found.")
                else:
                    st.info("No alerts saved yet. Run the live feed to capture blocked transactions.")
            else:
                st.info("No alerts saved yet.")

    # Render Tab 3 immediately on load
    update_history_tab()

    # ----------------------------------------------------------
    # TAB 1: Live Monitoring & Backend Loop
    # ----------------------------------------------------------
    if 'processed' not in st.session_state:
        st.session_state.processed = 0
        st.session_state.caught = 0
        st.session_state.history = pd.DataFrame(columns=X_test.columns.tolist() + ['Risk Score', 'Status'])
        st.session_state.last_fraud = None 

    with tab1:
        c1, c2, c3 = st.columns(3)
        kpi_proc = c1.empty()
        kpi_fraud = c2.empty()
        kpi_stat = c3.empty()
        
        st.divider()
        viz_col, log_col = st.columns([1.5, 2])
        
        with viz_col:
            st.subheader("AI Rationale (SHAP)")
            shap_box = st.empty()
            if not simulate_live and st.session_state.last_fraud is None:
                shap_box.info("Waiting for a blocked transaction to generate explanation...")
                
        with log_col:
            st.subheader("Live Transaction Log")
            table_box = st.empty()

        if simulate_live:
            fraud_idx = np.where(y_test == 1)[0]
            normal_idx = np.where(y_test == 0)[0]
            
            demo_sequence = []
            n_ptr, f_ptr = 0, 0
            
            while n_ptr < len(normal_idx) and f_ptr < len(fraud_idx):
                block = []
                for _ in range(9): 
                    if n_ptr < len(normal_idx):
                        block.append(normal_idx[n_ptr])
                        n_ptr += 1
                if f_ptr < len(fraud_idx): 
                    block.append(fraud_idx[f_ptr])
                    f_ptr += 1
                
                np.random.shuffle(block)
                demo_sequence.extend(block)

            for i in demo_sequence:
                if not simulate_live:
                    break
                
                txn = X_test.iloc[[i]]
                probs = model.predict_proba(txn)[0]
                risk = probs[1] * 100 
                is_fraud = 1 if probs[1] >= threshold else 0
                
                st.session_state.processed += 1
                
                if is_fraud == 1:
                    st.session_state.caught += 1
                    status = "Blocked 🛑"
                    st.session_state.last_fraud = txn 
                    
                    # Generate SHAP Plot
                    shap_vals = explainer(txn)
                    fig, ax = plt.subplots(figsize=(6, 4))
                    shap.plots.waterfall(shap_vals[0], show=False, max_display=8)
                    plt.title("Why was this blocked?", fontsize=12)
                    plt.tight_layout()
                    shap_box.pyplot(fig)
                    
                    # Save locally and instantly refresh Tab 3
                    alert_id = int(time.time() * 1000)
                    fig.savefig(f"{IMG_DIR}/alert_{alert_id}_shap.png", bbox_inches='tight')
                    txn.to_csv(f"{DATA_DIR}/alert_{alert_id}_data.csv", index=False)
                    update_history_tab()
                    
                    plt.clf() 
                else:
                    status = "Approved ✅"

                new_row = txn.copy()
                new_row['Risk Score'] = f"{risk:.1f}%"
                new_row['Status'] = status
                
                st.session_state.history = pd.concat([new_row, st.session_state.history], ignore_index=True).head(8)
                
                kpi_proc.metric("Transactions Processed", st.session_state.processed)
                kpi_fraud.metric("Fraud Blocked", st.session_state.caught)
                kpi_stat.metric("System Status", "Live 🟢")
                
                def color_row(val):
                    return 'background-color: rgba(255, 75, 75, 0.2)' if isinstance(val, str) and 'Blocked' in val else ''
                
                styled_df = st.session_state.history.style.map(color_row, subset=['Status'])
                table_box.dataframe(styled_df, use_container_width=True, hide_index=True)
                
                time.sleep(random.uniform(4.0, 5.0))
        else:
            if not st.session_state.history.empty:
                def color_row(val):
                    return 'background-color: rgba(255, 75, 75, 0.2)' if isinstance(val, str) and 'Blocked' in val else ''
                styled_df = st.session_state.history.style.map(color_row, subset=['Status'])
                table_box.dataframe(styled_df, use_container_width=True, hide_index=True)