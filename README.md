# Klasifikasi Detak Jantung EKG dengan 1D-CNN

Aplikasi Streamlit untuk mengklasifikasikan satu detak jantung EKG (187 titik sinyal) ke dalam 5 kelas:
N (Normal), S (Supraventricular), V (Ventricular), F (Fusion), dan Q (Unknown).

Model `ECG1DCNN` (3 blok konvolusi 32 → 64 → 128 filter) dibangun dari nol dengan PyTorch dan dilatih pada
dataset MIT-BIH Arrhythmia ([Kaggle: shayanfazeli/heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)).

| Metrik pada data uji (21,892 detak) | Nilai |
|---|---|
| Akurasi | 97.83% |
| Macro F1 | 88.54% |
| Weighted F1 | 97.70% |

## Isi repository

| File | Fungsi |
|---|---|
| `app.py` | Kode aplikasi Streamlit |
| `requirements.txt` | Daftar library (PyTorch versi CPU) |
| `best_ecg_1dcnn.pth` | Bobot model terbaik hasil training di Colab |
| `sample_test.csv` | 100 contoh detak dari `mitbih_test.csv` untuk demo |

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Fitur

- **Coba Contoh Data**: ambil detak acak (bisa difilter per kelas), lihat sinyal dan probabilitas tiap kelas.
- **Upload CSV**: prediksi banyak detak sekaligus. Format sama seperti `mitbih_*.csv`: tanpa header,
  187 kolom sinyal, opsional kolom ke-188 berisi label 0–4 untuk menghitung akurasi.

> Proyek akademik. Bukan alat diagnosis medis.
