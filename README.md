# Prediksi Risiko Burnout Mahasiswa

App prediksi `burnout_risk_level` (level 0/1/2; arti resmi tiap level belum
terkonfirmasi, jadi ditulis apa adanya). Dataset latih sintetis, app ini
untuk keperluan tugas/eksperimen.

Modelnya Logistic Regression (C=10), dipilih dari perbandingan lawan
Decision Tree & Random Forest berdasarkan F1-macro (split 80:20 stratified,
random_state=42, imputasi median + StandardScaler). Test accuracy 0.6944,
F1-macro 0.6978. Bobot model disimpan sebagai `model_weights.json`
(median imputasi, scaler mean/scale, coef, intercept).

## Live publik (GitHub Pages)

Versi web statisnya live di GitHub Pages repo ini (`index.html`), inference
model yang sama persis jalan di browser. Tinggal buka URL Pages-nya, tanpa
install apa pun.

## Versi Streamlit

`app.py` + `model_weights.json` + `requirements.txt` siap deploy ke
Streamlit Community Cloud: buka https://share.streamlit.io, login pakai
akun GitHub pemilik repo ini, **Create app** → pilih repo ini, branch
`main`, main file path `app.py` → **Deploy**.

Jalan lokal:

```bash
pip install -r requirements.txt
streamlit run app.py
```
