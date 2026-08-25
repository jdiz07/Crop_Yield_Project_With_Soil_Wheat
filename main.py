"""
main.py — Crop Yield Prediction System (Streamlit GUI)
Author: Muhammad Junaid

Run with (from the project root):
    streamlit run main.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Crop Yield Prediction System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "model")


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "crop_yield_model.keras"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    soil_encoder = joblib.load(os.path.join(MODEL_DIR, "soil_encoder.joblib"))
    crop_encoder = joblib.load(os.path.join(MODEL_DIR, "crop_encoder.joblib"))
    with open(os.path.join(MODEL_DIR, "feature_columns.json")) as f:
        meta = json.load(f)
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    metrics = None
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    return model, scaler, soil_encoder, crop_encoder, meta, metrics


try:
    model, scaler, soil_encoder, crop_encoder, meta, metrics = load_artifacts()
    ARTIFACTS_OK = True
except Exception as e:
    ARTIFACTS_OK = False
    load_error = str(e)


# --------------------------------------------------------------------------
# Minimal custom styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {font-size: 2.1rem; font-weight: 800; color: #1b5e20; margin-bottom:0;}
    .subtitle {color:#4e6b4f; margin-top:0; font-size:1rem;}
    .metric-card {
        background:#f1f8f2; border:1px solid #d7ead8; border-radius:12px;
        padding:14px 18px; text-align:center;
    }
    .result-box {
        background:linear-gradient(135deg,#e8f5e9,#f1f8f2);
        border:1px solid #a5d6a7; border-radius:16px; padding:24px;
        text-align:center;
    }
    .result-value {font-size:2.6rem; font-weight:800; color:#1b5e20;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-title">🌾 Crop Yield Prediction System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Predicts crop yield (tonnes/hectare) from soil nutrients, '
    'soil pH, weather conditions and farm area using a Keras neural network.</p>',
    unsafe_allow_html=True,
)
st.divider()

if not ARTIFACTS_OK:
    st.error(
        "Model artifacts were not found. Run `model/train_model.py` first to "
        "generate crop_yield_model.keras, scaler.joblib and the encoders.\n\n"
        f"Details: {load_error}"
    )
    st.stop()

# --------------------------------------------------------------------------
# Sidebar — navigation + model info
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["🔮 Predict Yield", "📊 Batch Prediction (CSV)", "ℹ️ Model Info"])

    st.divider()
    st.caption("Model performance (held-out test set)")
    if metrics:
        st.metric("R² Score", f"{metrics['r2']:.3f}")
        st.metric("MAE", f"{metrics['mae']:.2f} t/ha")
        st.metric("RMSE", f"{metrics['rmse']:.2f} t/ha")
    st.divider()
    st.caption("Built by Muhammad Junaid • Streamlit + Keras")


def make_prediction(nitrogen, phosphorus, potassium, ph, temperature,
                     humidity, rainfall, area, soil_type, crop_type):
    soil_enc = soil_encoder.transform([soil_type])[0]
    crop_enc = crop_encoder.transform([crop_type])[0]
    row = np.array([[nitrogen, phosphorus, potassium, ph, temperature,
                      humidity, rainfall, area, soil_enc, crop_enc]], dtype=float)
    row_scaled = scaler.transform(row)
    pred = model.predict(row_scaled, verbose=0).flatten()[0]
    return max(pred, 0.0)


# --------------------------------------------------------------------------
# Page: Predict Yield (single record, form-based)
# --------------------------------------------------------------------------
if page == "🔮 Predict Yield":
    col_form, col_result = st.columns([1.3, 1])

    with col_form:
        st.subheader("Enter Field Conditions")

        t1, t2 = st.tabs(["🌱 Soil & Crop", "🌦️ Weather & Area"])

        with t1:
            c1, c2 = st.columns(2)
            with c1:
                soil_type = st.selectbox("Soil Type", meta["soil_classes"])
                nitrogen = st.slider("Nitrogen (N, kg/ha)", 0.0, 140.0, 75.0)
                phosphorus = st.slider("Phosphorus (P, kg/ha)", 0.0, 100.0, 45.0)
            with c2:
                crop_type = st.selectbox("Crop Type", meta["crop_classes"])
                potassium = st.slider("Potassium (K, kg/ha)", 0.0, 120.0, 55.0)
                ph = st.slider("Soil pH", 3.5, 9.0, 6.5, step=0.1)

        with t2:
            c3, c4 = st.columns(2)
            with c3:
                temperature = st.slider("Temperature (°C)", 5.0, 45.0, 26.0)
                humidity = st.slider("Humidity (%)", 10.0, 100.0, 65.0)
            with c4:
                rainfall = st.slider("Rainfall (mm)", 0.0, 1000.0, 180.0)
                area = st.number_input("Farm Area (hectares)", 0.2, 500.0, 5.0, step=0.5)

        predict_clicked = st.button("🔍 Predict Yield", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Prediction")
        if predict_clicked:
            with st.spinner("Running inference..."):
                yield_per_ha = make_prediction(
                    nitrogen, phosphorus, potassium, ph, temperature,
                    humidity, rainfall, area, soil_type, crop_type,
                )
                total_yield = yield_per_ha * area

            st.markdown(
                f"""
                <div class="result-box">
                    <div style="font-size:1rem;color:#33513a;">Predicted Yield</div>
                    <div class="result-value">{yield_per_ha:.2f} t/ha</div>
                    <div style="color:#4e6b4f;margin-top:6px;">
                        ≈ {total_yield:.2f} tonnes total on {area:.1f} ha of {crop_type.lower()}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                "Prediction from the trained Keras regression model. "
                "Estimate quality depends on how closely inputs match the training data range."
            )
        else:
            st.info("Fill in the field conditions and click **Predict Yield**.")

# --------------------------------------------------------------------------
# Page: Batch prediction via CSV upload
# --------------------------------------------------------------------------
elif page == "📊 Batch Prediction (CSV)":
    st.subheader("Batch Prediction from CSV")
    st.write(
        "Upload a CSV with columns: "
        + ", ".join(meta["numeric_cols"] + meta["categorical_cols"])
    )

    template = pd.DataFrame([{
        **{c: 0 for c in meta["numeric_cols"]},
        "Soil_Type": meta["soil_classes"][0],
        "Crop_Type": meta["crop_classes"][0],
    }])
    st.download_button(
        "⬇️ Download CSV template",
        template.to_csv(index=False),
        file_name="crop_yield_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            missing = set(meta["numeric_cols"] + meta["categorical_cols"]) - set(batch_df.columns)
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
            else:
                preds = []
                for _, row in batch_df.iterrows():
                    preds.append(make_prediction(
                        row["Nitrogen"], row["Phosphorus"], row["Potassium"], row["Soil_pH"],
                        row["Temperature_C"], row["Humidity_pct"], row["Rainfall_mm"],
                        row["Area_Hectares"], row["Soil_Type"], row["Crop_Type"],
                    ))
                batch_df["Predicted_Yield_t_per_ha"] = np.round(preds, 3)
                st.success(f"Predicted yield for {len(batch_df)} records.")
                st.dataframe(batch_df, use_container_width=True)
                st.download_button(
                    "⬇️ Download predictions",
                    batch_df.to_csv(index=False),
                    file_name="crop_yield_predictions.csv",
                    mime="text/csv",
                )
                st.bar_chart(batch_df.groupby("Crop_Type")["Predicted_Yield_t_per_ha"].mean())
        except Exception as e:
            st.error(f"Could not process file: {e}")

# --------------------------------------------------------------------------
# Page: Model info
# --------------------------------------------------------------------------
else:
    st.subheader("Model Information")
    c1, c2, c3 = st.columns(3)
    if metrics:
        c1.markdown(f'<div class="metric-card"><h3>{metrics["r2"]:.3f}</h3>R² Score</div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h3>{metrics["mae"]:.2f}</h3>MAE (t/ha)</div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><h3>{metrics["rmse"]:.2f}</h3>RMSE (t/ha)</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("**Architecture:** Dense(128) → BatchNorm → Dropout → Dense(64) → Dropout → Dense(32) → Dense(1)")
    st.markdown(f"**Input features ({len(meta['feature_order'])}):** " + ", ".join(meta["feature_order"]))
    st.markdown(f"**Target:** {meta['target_col']}")

    history_img = os.path.join(MODEL_DIR, "training_history.png")
    if os.path.exists(history_img):
        st.image(history_img, caption="Training loss / MAE curves")

    with st.expander("Show raw model summary"):
        lines = []
        model.summary(print_fn=lambda x: lines.append(x))
        st.code("\n".join(lines))
