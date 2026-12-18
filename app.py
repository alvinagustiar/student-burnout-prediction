"""Streamlit app: prediksi burnout_risk_level (level 0/1/2).

Model dibaca dari model_weights.json (bobot Logistic Regression C=10).
Runtime hanya butuh streamlit + numpy, tanpa pickle/joblib/sklearn.
"""
import json
import os

import numpy as np
import streamlit as st

LABELS = {
    "weekly_study_hours": "Jam belajar per minggu",
    "sleep_duration_hours": "Durasi tidur per hari (jam)",
    "enrolled_credits": "SKS yang diambil",
    "daily_screen_time_hours": "Screen time per hari (jam)",
    "previous_semester_gpa": "IPK semester sebelumnya (skala 0-100)",
    "commute_time_minutes": "Waktu perjalanan (menit)",
}


@st.cache_resource
def load_weights():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_weights.json")
    with open(path) as f:
        return json.load(f)


def predict(weights, values):
    """values: list float/None urut sesuai weights['features'].
    None/kosong diimputasi median train, lalu scaling, lalu softmax."""
    x = np.array(
        [weights["median_imputation"][i] if v is None else float(v)
         for i, v in enumerate(values)],
        dtype=float,
    )
    x = (x - np.array(weights["scaler_mean"])) / np.array(weights["scaler_scale"])
    logits = np.array(weights["coef"]) @ x + np.array(weights["intercept"])
    logits = logits - logits.max()
    proba = np.exp(logits) / np.exp(logits).sum()
    level = weights["classes"][int(np.argmax(proba))]
    return level, proba


def main():
    st.set_page_config(page_title="Prediksi Risiko Burnout Mahasiswa")
    st.title("Prediksi Risiko Burnout Mahasiswa")
    st.caption(
        "Model Logistic Regression (C=10), test accuracy 0.6944, F1-macro 0.6978. "
        "Hasilnya level 0/1/2 apa adanya (arti resmi tiap level belum terkonfirmasi). "
        "Dataset latih sintetis, buat keperluan tugas/eksperimen aja ya."
    )
    weights = load_weights()

    values = []
    for i, feat in enumerate(weights["features"]):
        values.append(
            st.number_input(
                LABELS.get(feat, feat),
                value=float(weights["median_imputation"][i]),
                key=feat,
            )
        )

    if st.button("Prediksi"):
        level, proba = predict(weights, values)
        st.subheader(f"Prediksi: level {level}")
        for cls, p in zip(weights["classes"], proba):
            st.write(f"Level {cls}: {p:.1%}")
            st.progress(float(p))


if __name__ == "__main__":
    main()
