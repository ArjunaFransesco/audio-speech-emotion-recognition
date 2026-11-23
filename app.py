import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Acoustic Speech Emotion Recognition & Spectrogram Classifier",
    page_icon="🤖",
    layout="wide"
)

st.title("🎯 Acoustic Speech Emotion Recognition & Spectrogram Classifier")
st.markdown("**Domain**: `Audio & DSP / Speech ML` | **Tech Stack**: `Librosa, PyTorch, Streamlit`")
st.markdown("**Author**: [Arjuna Fransesco](https://github.com/ArjunaFransesco) | **GitHub**: [Portfolio Repositories](https://github.com/ArjunaFransesco?tab=repositories)")
st.markdown("---")

col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("⚙️ Domain Input Telemetry")
    mfcc_coeff_1_mean = st.slider("Mfcc Coeff 1 Mean", float(-450.0), float(-80.0), float(-240.0))
    spectral_centroid_hz = st.slider("Spectral Centroid Hz", float(400.0), float(4200.0), float(1850.0))
    zero_crossing_rate = st.slider("Zero Crossing Rate", float(0.01), float(0.25), float(0.085))
    chroma_stft_mean = st.slider("Chroma Stft Mean", float(0.1), float(0.85), float(0.42))
    rms_energy_envelope = st.slider("Rms Energy Envelope", float(0.005), float(0.22), float(0.065))
    pitch_f0_median_hz = st.slider("Pitch F0 Median Hz", float(75.0), float(380.0), float(195.0))

with col2:
    st.subheader("🔮 Predictive Model Inference")
    model_path = os.path.join(os.path.dirname(__file__), "models/model_pipeline.joblib")
    scaler_path = os.path.join(os.path.dirname(__file__), "models/scaler.joblib")
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        input_df = pd.DataFrame([{"mfcc_coeff_1_mean": mfcc_coeff_1_mean, "spectral_centroid_hz": spectral_centroid_hz, "zero_crossing_rate": zero_crossing_rate, "chroma_stft_mean": chroma_stft_mean, "rms_energy_envelope": rms_energy_envelope, "pitch_f0_median_hz": pitch_f0_median_hz}])
        input_scaled = scaler.transform(input_df)
        pred = model.predict(input_scaled)[0]
        
        st.markdown("#### Real-Time Prediction Output")
        st.info(f"Predicted `emotion_detected_class`: **{pred}**")
        
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_scaled)[0]
            st.progress(float(probs[1]) if len(probs) > 1 else float(probs[0]))
            st.caption(f"Confidence Probability Score: **{np.max(probs):.2%}**")
    else:
        st.warning("Model or Scaler artifact not found in models/ directory.")

st.markdown("---")
st.markdown("### 📊 Benchmark Metrics")
metrics_path = os.path.join(os.path.dirname(__file__), "reports/metrics.json")
if os.path.exists(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    st.json(metrics_data)
