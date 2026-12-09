# -*- coding: utf-8 -*-
"""
Aplikasi Prediksi Biaya Asuransi Kesehatan (charges)
Model final : Random Forest Regressor (hasil hyperparameter tuning)
Dataset     : Medical Cost Personal Dataset (insurance.csv)

Angka pada aplikasi ini identik dengan laporan (Kelompok 15.pdf):
  - Tabel 3.10 / 4.1  : perbandingan performa 4 model
  - Tabel 4.9         : prediksi tiga profil peserta contoh
Model yang dipakai untuk prediksi interaktif = "RF tuning" (model final, R² = 0,8778).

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

# Perbandingan performa 4 model — sama persis dengan laporan (Tabel 3.10 / 4.1).
COMPARISON = [
    # Model, MAE, RMSE, R2
    ("Linear Regression (dasar)", "4.181,19", "5.796,28", "0,7836"),
    ("Linear Regression + interaksi", "2.464,93", "4.439,98", "0,8730"),
    ("Random Forest (awal)", "2.548,01", "4.578,14", "0,8650"),
    ("Random Forest (tuning) — model final", "2.490,10", "4.356,18", "0,8778"),
]

# Prediksi tiga profil contoh — sama persis dengan laporan (Tabel 4.9).
PROFILE_PRED = [
    # Profil, LR dasar, LR+interaksi, RF awal, RF tuning
    ("30 th, laki-laki, BMI 25,5, 2 anak, non-perokok", "4.548", "5.935", "6.910", "6.082"),
    ("45 th, perempuan, BMI 24, 1 anak, perokok", "31.429", "23.316", "24.594", "22.696"),
    ("45 th, perempuan, BMI 35, 1 anak, perokok", "35.137", "43.831", "42.674", "43.193"),
]


@st.cache_resource(show_spinner="Memuat model...")
def get_model():
    return load_model(MODEL_DIR)


@st.cache_data
def load_meta():
    with open(os.path.join(MODEL_DIR, "model_config.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    model = get_model()
    meta = load_meta()
    metrics = meta.get("metrics_test", {})
    fi = meta.get("feature_importance", {})

    # ---------- header ----------
    st.title("🏥 Prediksi Biaya Asuransi Kesehatan")
    st.caption(
        "Model **Random Forest Regressor (tuning)** — model final • Dataset *Medical Cost Personal* (1.338 peserta) • "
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
        st.metric(label="Estimasi biaya asuransi (charges) — model Random Forest (tuning)", value=f"USD {pred:,.2f}")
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
        st.subheader("Performa Model Final (data uji)")
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{metrics.get('MAE', 0):,.0f}".replace(",", "."))
        c2.metric("RMSE", f"{metrics.get('RMSE', 0):,.0f}".replace(",", "."))
        c3.metric("R²", f"{metrics.get('R2', 0):.4f}".replace(".", ","))
        st.caption(f"Random Forest (tuning) diuji pada {meta.get('n_test', 268)} data (20%), random_state=42. "
                   "Angka sama dengan laporan (Tabel 3.10 & 4.1).")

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
        fig.update_layout(height=300, margin=dict(l=10, r=30, t=10, b=10),
                          xaxis_title="Importance", yaxis_title="")
        st.plotly_chart(fig, width="stretch")

    # ---------- comparison with report ----------
    st.divider()
    st.subheader("Perbandingan Performa Model (sama dengan laporan, Tabel 3.10 / 4.1)")
    df_cmp = pd.DataFrame(COMPARISON, columns=["Model", "MAE", "RMSE", "R²"])
    st.dataframe(df_cmp, hide_index=True, width="stretch")
    st.caption(
        "Catatan: tabel perbandingan awal pada notebook menampilkan **Random Forest (awal)** "
        "(MAE 2.548,01 · RMSE 4.578,14 · R² 0,8650). Aplikasi ini memakai **Random Forest (tuning)** "
        "yang merupakan **model final** (MAE 2.490,10 · RMSE 4.356,18 · R² 0,8778) — sama dengan kesimpulan laporan."
    )

    st.subheader("Prediksi Tiga Profil Contoh (sama dengan laporan, Tabel 4.9)")
    df_prof = pd.DataFrame(PROFILE_PRED,
                           columns=["Profil", "LR dasar", "LR + interaksi", "RF awal", "RF tuning"])
    st.dataframe(df_prof, hide_index=True, width="stretch")
    st.caption("Nilai prediksi pada aplikasi = kolom **RF tuning** (model final). Satuan: USD, dibulatkan.")

    st.divider()
    with st.expander("Tentang model & catatan metodologis", expanded=False):
        st.markdown(
            "**Model final:** Random Forest Regressor, hiperparameter terbaik "
            "`max_depth=6`, `min_samples_leaf=5`, `max_features=1.0`, `n_estimators=100` "
            "(dipilih via `GridSearchCV` + Stratified 5-Fold CV, stratifikasi status merokok).\n\n"
            "- Praproses: One-Hot Encoding (`drop='first'`) untuk `sex`, `smoker`, `region`; "
            "`age`, `bmi`, `children` apa adanya.\n"
            "- Inferensi memakai parameter pohon yang diekspor (`forest.json`), identik dengan model scikit-learn.\n"
            "- Hubungan bersifat **asosiatif/prediktif**, bukan kausal. Dataset hanya 6 fitur, tanpa riwayat penyakit."
        )


if __name__ == "__main__":
    main()
