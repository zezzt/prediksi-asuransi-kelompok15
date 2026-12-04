# Deployment Streamlit — Prediksi Biaya Asuransi Kesehatan

Aplikasi web interaktif (Streamlit) untuk memprediksi **biaya asuransi kesehatan (`charges`)**
menggunakan model **Random Forest Regressor** hasil *hyperparameter tuning*.

## Struktur folder

```
streamlit/
├─ app.py                 # aplikasi utama Streamlit
├─ forest.py              # inferensi Random Forest (NumPy, tanpa scikit-learn saat runtime)
├─ requirements.txt
├─ .streamlit/config.toml # tema
├─ netlify.toml           # (opsional) contoh konfigurasi bila di-deploy ke Netlify
└─ model/
   ├─ forest.json         # 100 pohon keputusan (parameter hasil training)
   └─ model_config.json   # urutan fitur, kategori, metrik, feature importance
```

> Model diekspor ke parameter pohon (`forest.json`). Ini membuat aplikasi **tidak perlu
> scikit-learn saat dijalankan** dan tahan terhadap perbedaan versi library.

## Menjalankan secara lokal

```bash
cd deployment/streamlit
python -m pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud

1. Unggah folder ini (atau seluruh repo) ke GitHub.
2. Buka <https://share.streamlit.io> → **New app**.
3. Pilih repo, branch, dan **Main file path**: `deployment/streamlit/app.py`.
4. Klik **Deploy**. (Tidak perlu secret apa pun.)

## Deploy ke Hugging Face Spaces (Streamlit)

1. Buat Space baru, pilih **SDK: Streamlit**.
2. Unggah **seluruh isi folder `streamlit/`** ke root Space (termasuk folder `model/`).
3. Space akan otomatis menjalankan `app.py`.

## Tentang model

- Algoritma: Random Forest Regressor (100 pohon).
- Hiperparameter: `max_depth=6`, `min_samples_leaf=5`, `max_features=1.0`, `n_estimators=100`
  (GridSearchCV + Stratified 5-Fold CV, stratifikasi status merokok).
- Data uji (20%, `random_state=42`): **MAE ≈ 2.490**, **RMSE ≈ 4.356**, **R² ≈ 0,878**.

Input: `age`, `sex`, `bmi`, `children`, `smoker`, `region`. Output: estimasi `charges` (USD).

> Prediksi bersifat **asosiatif/prediktif**, bukan kausal.
