# -*- coding: utf-8 -*-
"""
Aplikasi Prediksi Biaya Asuransi Kesehatan (charges)
Model : Random Forest Regressor (hasil hyperparameter tuning)
Dataset: Medical Cost Personal Dataset (insurance.csv)

Versi ini adalah deployment berbasis **Streamlit**.
Jalankan lokal:
    pip install -r requirements.txt
    streamlit run app.py
"""
import os
import json
import numpy as np
import pandas as pd
import streamlit as st

from forest import load_model

st.set_page_config(
    page_title="Prediksi Biaya Asuransi Kesehatan",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")

EXAMPLE = {
    "non-perokok (BMI 25,5)": dict(age=30, sex="male", bmi=25.5, children=2, smoker="no", region="southeast"),
    "perokok (BMI 24)": dict(age=45, sex="female", bmi=24.0, children=1, smoker="yes", region="northwest"),
    "perokok obesitas (BMI 35)": dict(age=45, sex="female", bmi=35.0, children=1, smoker="yes", region="northwest"),
}


@st.cache_resource(show_spinner="Memuat model...")
def get_model():
    return load_model(MODEL_DIR)


@st.cache_data
def load_meta():
    path = os.path.join(MODEL_DIR, "model_config.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    model = get_model()
    meta = load_meta()
    metrics = meta.get("metrics_test", {})
    fi = meta.get("feature_importance", {})

    # ---------- header ----------
    st.title("🏥 Prediksi Biaya Asuransi Kesehatan")
    st.caption(
        "Model **Random Forest Regressor** (tuned) • Dataset *Medical Cost Personal* (1.338 peserta) • "
        "Proyek Sains Data Kelompok 15, Institut Teknologi Sumatera"
    )

    # ---------- sidebar inputs ----------
    st.sidebar.header("Input Data Peserta")
    contoh = st.sidebar.selectbox("Muat contoh cepat (opsional)", ["pilih manual"] + list(EXAMPLE.keys()))
    base = EXAMPLE.get(contoh, dict(age=30, sex="male", bmi=25.5, children=2, smoker="no", region="southeast"))

    age = st.sidebar.slider("Usia (tahun)", 18, 64, int(base["age"]))
    sex = st.sidebar.selectbox("Jenis kelamin", ["female", "male"], index=["female", "male"].index(base["sex"]))
    bmi = st.sidebar.number_input("BMI (kg/m²)", min_value=15.0, max_value=55.0,
                                  value=float(base["bmi"]), step=0.1, format="%.1f")
    children = st.sidebar.slider("Jumlah anak/dependen", 0, 5, int(base["children"]))
    smoker = st.sidebar.selectbox("Status merokok", ["no", "yes"], index=["no", "yes"].index(base["smoker"]))
    region = st.sidebar.selectbox("Wilayah", ["northeast", "northwest", "southeast", "southwest"],
                                  index=["northeast", "northwest", "southeast", "southwest"].index(base["region"]))

    row = dict(age=age, sex=sex, bmi=bmi, children=children, smoker=smoker, region=region)
    pred, spread = model.predict_one(row)

    # ---------- main layout ----------
    col1, col2 = st.columns([1.15, 1])

    with col1:
        st.subheader("Hasil Prediksi")
        st.metric(label="Estimasi biaya asuransi (charges)", value=f"USD {pred:,.2f}")
        lo, hi = max(0, pred - 1.96 * spread), pred + 1.96 * spread
        st.caption(f"Rentang indikatif antar-pohon (≈95%): USD {lo:,.0f} – USD {hi:,.0f}")
        st.info("Prediksi ini adalah **estimasi statistik**, bukan kepastian. "
                "Faktor dominan biaya adalah status merokok, lalu BMI dan usia.")

        st.subheader("Profil yang dimasukkan")
        prof = pd.DataFrame({
            "Atribut": ["Usia", "Jenis kelamin", "BMI", "Jumlah anak", "Status merokok", "Wilayah"],
            "Nilai": [f"{age} tahun", str(sex), f"{bmi:.1f}", str(children), str(smoker), str(region)],
        })
        st.dataframe(prof, hide_index=True, width="stretch")

    with col2:
        st.subheader("Performa Model (data uji)")
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{metrics.get('MAE', 0):,.0f}")
        c2.metric("RMSE", f"{metrics.get('RMSE', 0):,.0f}")
        c3.metric("R²", f"{metrics.get('R2', 0):.4f}")
        st.caption(f"Diuji pada {meta.get('n_test', 268)} data (20%) dengan random_state=42.")

        st.subheader("Kepentingan Fitur")
        import plotly.graph_objects as go
        imp = pd.Series(fi).sort_values(ascending=True)
        label_map = {"smoker_yes": "Status merokok", "bmi": "BMI", "age": "Usia", "children": "Jumlah anak",
                     "sex_male": "Jenis kelamin", "region_northwest": "Wilayah NW",
                     "region_southeast": "Wilayah SE", "region_southwest": "Wilayah SW"}
        labels = [label_map.get(k, k) for k in imp.index]
        fig = go.Figure(go.Bar(x=imp.values, y=labels, orientation="h",
                               marker_color="#2E86C1",
                               text=[f"{v:.3f}" for v in imp.values], textposition="outside"))
        fig.update_layout(height=320, margin=dict(l=10, r=30, t=10, b=10),
                          xaxis_title="Importance", yaxis_title="")
        st.plotly_chart(fig, width="stretch")

    st.divider()
    with st.expander("Tentang model & catatan metodologis", expanded=False):
        st.markdown(
            "**Model:** Random Forest Regressor, hiperparameter terbaik "
            "`max_depth=6`, `min_samples_leaf=5`, `max_features=1.0`, `n_estimators=100` "
            "(dipilih via `GridSearchCV` + Stratified 5-Fold CV, stratifikasi status merokok).\n\n"
            "- Praproses: One-Hot Encoding (`drop='first'`) untuk `sex`, `smoker`, `region`; "
            "`age`, `bmi`, `children` apa adanya.\n"
            "- Inferensi memakai parameter pohon yang diekspor (`forest.json`), identik dengan model sklearn.\n"
            "- Hubungan bersifat **asosiatif/prediktif**, bukan kausal. Dataset hanya 6 fitur, tanpa riwayat penyakit."
        )


if __name__ == "__main__":
    main()
