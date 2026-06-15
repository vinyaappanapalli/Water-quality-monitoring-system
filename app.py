import os
import io
import time
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import plotly.express as px
from src.utils import generate_mock_water_dataset, plot_confusion_matrix, plot_feature_importance, DATA_FILE, MODEL_FILE, PREPROCESSOR_FILE, load_model_comparison_csv, plot_model_comparison_bars, plot_model_radar
from src.wqi import compute_wqi, plot_wqi_gauge, plot_parameter_contribution, get_wqi_explanation
from src.alerts import generate_alerts, render_alert_banner

st.set_page_config(page_title="Intelligent Water Analyzer", page_icon="💧", layout="wide")

import os
import base64

def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Dynamically load the user's custom background image
bg_url = 'url("https://images.unsplash.com/photo-1500367215255-0e0b214876ec?q=80&w=2560&auto=format&fit=crop")'
if os.path.exists("background.jpg"):
    bg_url = f'url("data:image/jpeg;base64,{get_base64("background.jpg")}")'
elif os.path.exists("background.png"):
    bg_url = f'url("data:image/png;base64,{get_base64("background.png")}")'

st.markdown(f"""
<style>
    .stApp {{
        background: {bg_url} center center fixed !important;
        background-size: cover !important;
    }}
</style>
""", unsafe_allow_html=True)

# Apply custom CSS
st.markdown("""
<style>
    /* ── STUNNING WATER THEME ─────────────────────────── */
    .block-container {
        background: rgba(10, 22, 40, 0.70);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        padding: 3rem !important;
        border-radius: 20px;
        box-shadow: 0 10px 40px 0 rgba(0, 0, 0, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-top: 2rem;
        margin-bottom: 2rem;
    }

    h1, h2, h3 {
        text-shadow: 0 2px 4px rgba(0,0,0,0.5);
    }

    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #0284c7, #0369a1);
        color: white;
        font-weight: bold;
        border-radius: 12px;
        border: none;
        padding: 0.75rem 0;
        box-shadow: 0 4px 15px rgba(2, 132, 199, 0.4);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #0ea5e9, #0284c7);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(2, 132, 199, 0.6);
        color: white !important;
    }
    .prediction-box-safe {
        padding: 20px;
        background-color: #dcfce7;
        border-left: 5px solid #22c55e;
        border-radius: 5px;
        margin-top: 20px;
    }
    .prediction-box-unsafe {
        padding: 20px;
        background-color: #fee2e2;
        border-left: 5px solid #ef4444;
        border-radius: 5px;
        margin-top: 20px;
    }
    
    /* ── Alert Banners ─────────────────────────── */
    .alert-none {
        background: linear-gradient(135deg, #00c853, #00e676);
        color: #fff;
        padding: 18px 24px;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 700;
        margin: 16px 0;
        box-shadow: 0 4px 20px rgba(0,200,83,0.4);
    }
    
    .alert-caution {
        background: linear-gradient(135deg, #f9a825, #ffeb3b);
        color: #1a1a1a;
        padding: 18px 24px;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 700;
        margin: 16px 0;
        box-shadow: 0 4px 20px rgba(249,168,37,0.4);
    }
    
    .alert-warning {
        background: linear-gradient(135deg, #e65100, #ff6f00);
        color: #fff;
        padding: 18px 24px;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 700;
        margin: 16px 0;
        box-shadow: 0 4px 20px rgba(230,81,0,0.4);
    }
    
    .alert-danger {
        background: linear-gradient(135deg, #b71c1c, #d50000);
        color: #fff;
        padding: 20px 24px;
        border-radius: 12px;
        font-size: 20px;
        font-weight: 700;
        margin: 16px 0;
        box-shadow: 0 4px 30px rgba(213,0,0,0.6);
        animation: pulse-danger 2s infinite;
    }
    
    @keyframes pulse-danger {
        0%   { box-shadow: 0 4px 30px rgba(213,0,0,0.6); }
        50%  { box-shadow: 0 4px 50px rgba(213,0,0,1.0); }
        100% { box-shadow: 0 4px 30px rgba(213,0,0,0.6); }
    }
    
    /* ── WQI Section ───────────────────────────── */
    .wqi-card {
        background: #0d1f3c;
        border: 1px solid #1e88e5;
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
    }
    
    .precaution-item {
        background: rgba(30,136,229,0.1);
        border-left: 4px solid #1e88e5;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
        font-size: 14px;
        color: #e0e0e0;
    }
    
    .precaution-danger {
        border-left-color: #d50000;
        background: rgba(213,0,0,0.08);
    }
    
    /* ── Model Comparison Tabs ─────────────────── */
    .stTabs [data-baseweb="tab"] {
        font-size: 15px;
        font-weight: 600;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        color: #1e88e5 !important;
        border-bottom: 3px solid #1e88e5 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("💧 Intelligent Water Quality Prediction & Analysis System")
st.markdown("Predict the safety of water samples using Machine Learning models trained on historical data.")

@st.cache_resource
def load_models():
    """Load preprocessor and trained machine learning model."""
    try:
        model_data = joblib.load(MODEL_FILE)
        preprocessor = joblib.load(PREPROCESSOR_FILE)
        return model_data, preprocessor
    except FileNotFoundError:
        st.error(f"Model files not found. Please run the `src/ml_pipeline.py` script to train the model.")
        return None, None

@st.cache_data
def load_dataset():
    """Load the original dataset for EDA."""
    return generate_mock_water_dataset(DATA_FILE)
    
df = load_dataset()
model_data, preprocessor = load_models()

def calculate_effect_score(row):
    """
    Calculates a bespoke Pollution Effect Score (0 to 100) based on
    deviations from WHO and EPA water quality guidelines.
    100 = Extremely polluted. 0 = Pure.
    """
    score = 0.0
    # pH (Ideal: 6.5 - 8.5)
    ph = row.get('ph', 7.0)
    if ph < 6.5 or ph > 8.5:
        score += abs(ph - 7.5) * 8
        
    # Sulfate (Ideal: < 250 mg/L)
    sulfate = row.get('Sulfate', 0)
    if sulfate > 250:
        score += (sulfate - 250) * 0.15
        
    # Chloramines (Ideal: < 4 ppm)
    chloramines = row.get('Chloramines', 0)
    if chloramines > 4:
        score += (chloramines - 4) * 3
        
    # Solids (Ideal: < 500 ppm, but often much higher in dataset)
    solids = row.get('Solids', 0)
    if solids > 10000:
        score += (solids - 10000) * 0.0005
        
    # Trihalomethanes (Ideal: < 80 μg/L)
    thm = row.get('Trihalomethanes', 0)
    if thm > 80:
        score += (thm - 80) * 0.6
        
    # Turbidity (Ideal: < 5 NTU)
    turbidity = row.get('Turbidity', 0)
    if turbidity > 5:
        score += (turbidity - 5) * 5
        
    return min(100.0, max(0.0, score))

tab1, tab2, tab3 = st.tabs(["📊 Data Dashboard", "🔍 Manual Prediction", "📁 Batch Prediction"])

with tab1:
    st.header("Dataset Overview & Analysis")
    st.dataframe(df.head(10), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribution of Potability")
        fig_pie = px.pie(df, names='Potability', title="Target Distribution",
                         labels={"Potability": "Safe (1) / Unsafe (0)"},
                         color_discrete_sequence=['#ef4444', '#22c55e'])
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col2:
        st.subheader("Correlation Heatmap")
        corr = df.corr()
        fig_heat = px.imshow(corr, color_continuous_scale="RdBu_r")
        st.plotly_chart(fig_heat, use_container_width=True)
        
    if model_data:
        st.subheader("Model Performance")
        
        comparison_df = load_model_comparison_csv()
        
        tab_bar, tab_radar, tab_table, tab_detail = st.tabs([
            "📊 Bar Comparison", 
            "🕸️ Radar Chart", 
            "📋 Metrics Table",
            "🔍 Model Detail"
        ])
        
        with tab_bar:
            st.plotly_chart(
                plot_model_comparison_bars(comparison_df),
                use_container_width=True
            )
            best_row = comparison_df.loc[comparison_df['f1'].idxmax()]
            st.success(
                f"🏆 Best Model: **{best_row['model_name']}** "
                f"with F1-Score: **{best_row['f1']:.4f}**"
            )
        
        with tab_radar:
            st.plotly_chart(
                plot_model_radar(comparison_df),
                use_container_width=True
            )
            st.info("Radar chart shows the trade-offs between models across all 5 metrics simultaneously.")
        
        with tab_table:
            st.dataframe(
                comparison_df.style.background_gradient(
                    subset=['f1', 'accuracy', 'roc_auc'],
                    cmap='RdYlGn'
                ),
                use_container_width=True
            )
        
        with tab_detail:
            # Load metrics to show accuracy
            acc_text = ""
            import json
            try:
                with open("models/metrics.json", "r") as f:
                    metrics = json.load(f)
                    best_metrics = metrics.get(model_data['model_name'], {})
                    if 'Accuracy' in best_metrics:
                        acc = best_metrics['Accuracy'] * 100
                        acc_text = f" | **Tested Accuracy:** `{acc:.2f}%`"
            except Exception:
                pass
                
            st.markdown(f"**Best Model In Use:** `{model_data['model_name']}` {acc_text}")
            if hasattr(model_data['model'], 'feature_importances_'):
                fig_imp = plot_feature_importance(model_data['model'].feature_importances_, model_data['feature_names'])
                st.plotly_chart(fig_imp, use_container_width=True)

with tab2:
    st.header("Single Sample Prediction")
    st.markdown("Enter the chemical properties of the water sample to predict its safety.")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        # 9 Features: ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity
        with col1:
            ph = st.number_input("pH (0-14)", min_value=0.0, max_value=14.0, value=7.08)
            hardness = st.number_input("Hardness (mg/L)", min_value=0.0, value=196.0)
            solids = st.number_input("Solids (ppm)", min_value=0.0, value=22014.0)
        with col2:
            chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, value=7.12)
            sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, value=333.0)
            conductivity = st.number_input("Conductivity (μS/cm)", min_value=0.0, value=426.0)
        with col3:
            organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, value=14.2)
            trihalomethanes = st.number_input("Trihalomethanes (μg/L)", min_value=0.0, value=66.0)
            turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, value=3.96)
            
        submitted = st.form_submit_button("Predict Safety")
        
        if submitted:
            if not model_data:
                st.error("Model is not loaded. Train the model first.")
            else:
                with st.spinner("Analyzing water properties..."):
                    time.sleep(1) # Add slight delay for user experience
                    # Feature array matching the training columns: ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']
                    input_data = pd.DataFrame([[ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]], columns=model_data['feature_names'])
                    
                    try:
                        processed_input = preprocessor.transform(input_data)
                        model = model_data['model']
                        pred = model.predict(processed_input)[0]
                        prob = model.predict_proba(processed_input)[0][1] if hasattr(model, 'predict_proba') else None
                        
                        # Apply our bespoke Effect Score
                        input_dict = {'ph': ph, 'Hardness': hardness, 'Solids': solids, 'Chloramines': chloramines, 'Sulfate': sulfate, 'Conductivity': conductivity, 'Organic_carbon': organic_carbon, 'Trihalomethanes': trihalomethanes, 'Turbidity': turbidity}
                        effect_score = calculate_effect_score(input_dict)
                        
                        label = "Safe" if pred == 1 else "Unsafe"
                        wqi_result = compute_wqi(input_dict)
                        alerts = generate_alerts(input_dict, wqi_result, label)
                        
                        if pred == 1:
                            conf = (prob * 100) if prob else 100
                            st.markdown(f'<div class="prediction-box-safe"><h3>✅ Safe for Consumption</h3><p>Confidence: {conf:.1f}%</p><p>💧 <b>Pollution Effect Score: {effect_score:.1f}/100</b> (Safe limits)</p></div>', unsafe_allow_html=True)
                        else:
                            conf = ((1 - prob) * 100) if prob else 100
                            st.markdown(f'<div class="prediction-box-unsafe"><h3>⚠️ Unsafe (Action Required)</h3><p>Confidence: {conf:.1f}%</p><p>☢️ <b>Pollution Effect Score: {effect_score:.1f}/100</b> (Toxicity guidelines exceeded)</p></div>', unsafe_allow_html=True)
                            
                        render_alert_banner(alerts)
                        
                        # ── WQI SECTION ──────────────────────────────
                        st.markdown("---")
                        st.subheader("🧪 Water Quality Index Analysis")
                        
                        # WQI + Safety Score dual gauge
                        st.plotly_chart(
                            plot_wqi_gauge(wqi_result), 
                            use_container_width=True
                        )
                        
                        # KPI row for WQI details
                        wqi_col1, wqi_col2, wqi_col3, wqi_col4 = st.columns(4)
                        wqi_col1.metric("WQI Score", f"{wqi_result['wqi']}")
                        wqi_col2.metric("Safety Score", f"{wqi_result['effect_score']}")
                        wqi_col3.metric("Risk Level", wqi_result['risk_level'])
                        wqi_col4.metric("Category", wqi_result['quality_category'])
                        
                        # Parameter contributions chart
                        st.plotly_chart(
                            plot_parameter_contribution(wqi_result),
                            use_container_width=True
                        )
                        
                        # Expandable WQI explanation table
                        with st.expander("📐 How is this score calculated?"):
                            st.markdown(get_wqi_explanation(wqi_result))
                    except Exception as e:
                        st.error(f"Error making prediction: {e}")

with tab3:
    st.header("Batch Process Multiple Samples")
    st.markdown("Upload a CSV file containing multiple water metrics to run batch predictions.")
    
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
    
    if uploaded_file and model_data:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write("Preview of Uploaded Data:")
            st.dataframe(batch_df.head(), use_container_width=True)
            
            missing_cols = set(model_data['feature_names']) - set(batch_df.columns)
            if missing_cols:
                st.error(f"Missing required columns in CSV: {missing_cols}")
            else:
                if st.button("Run Batch Prediction"):
                    with st.spinner("Processing batch jobs..."):
                        X_batch = batch_df[model_data['feature_names']]
                        batch_processed = preprocessor.transform(X_batch)
                        model = model_data['model']
                        preds = model.predict(batch_processed)
                        
                        batch_df['Prediction'] = ["Safe" if p == 1 else "Unsafe" for p in preds]
                        
                        if hasattr(model, 'predict_proba'):
                            probs = model.predict_proba(batch_processed)
                            batch_df['Confidence (%)'] = [round((p[1]*100 if pred == 1 else p[0]*100),1) for pred, p in zip(preds, probs)]
                        
                        # Add effect score to batch
                        batch_df['Pollution Effect Score (0-100)'] = batch_df.apply(calculate_effect_score, axis=1).round(1)
                        
                        st.success("Batch Prediction Complete!")
                        st.dataframe(batch_df)
                        
                        # Provide download button
                        csv = batch_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Predictions",
                            data=csv,
                            file_name="water_predictions.csv",
                            mime="text/csv",
                        )
        except Exception as e:
            st.error(f"Error processing CSV file: {str(e)}")
