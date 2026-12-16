"""
Aplikasi Streamlit: Klasifikasi Detak Jantung EKG dengan 1D-CNN (PyTorch)
Model: ECG1DCNN (3 blok konvolusi 32 -> 64 -> 128) yang dilatih pada MIT-BIH (Kaggle: shayanfazeli/heartbeat)

Jalankan lokal:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# ------------------------------------------------------------------ konfigurasi
st.set_page_config(page_title="Klasifikasi Detak Jantung EKG — 1D-CNN", page_icon="🫀", layout="wide")

BASE_DIR    = Path(__file__).parent
MODEL_PATH  = BASE_DIR / "best_ecg_1dcnn.pth"
SAMPLE_PATH = BASE_DIR / "sample_test.csv"
SIGNAL_LEN  = 187
FS          = 125   # frekuensi sampling dataset (Hz)

CLASSES = [
    {"kode": "N", "nama": "Normal",            "warna": "#257de0",
     "info": "Detak dari jalur listrik normal jantung."},
    {"kode": "S", "nama": "Supraventricular",  "warna": "#f47230",
     "info": "Detak prematur yang dipicu dari atas ventrikel (atrium)."},
    {"kode": "V", "nama": "Ventricular",       "warna": "#00b894",
     "info": "Detak prematur yang dipicu dari ventrikel; QRS lebar."},
    {"kode": "F", "nama": "Fusion",            "warna": "#f2a600",
     "info": "Gabungan detak normal dan detak ventrikular."},
    {"kode": "Q", "nama": "Unknown",           "warna": "#ee7fac",
     "info": "Detak alat pacu jantung (paced) atau tidak terklasifikasi."},
]
LABELS = [f"{c['kode']} ({c['nama']})" for c in CLASSES]

# Hasil evaluasi model di notebook (mitbih_test.csv, 21,892 sampel)
TEST_METRICS = {"Akurasi": "97.83%", "Macro F1": "88.54%", "Weighted F1": "97.70%"}


# ------------------------------------------------------------------ model (harus sama persis dengan notebook)
class ECG1DCNN(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 5, dropout: float = 0.3):
        super().__init__()

        def conv_block(c_in, c_out):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2),
            )

        self.block1  = conv_block(in_channels, 32)
        self.block2  = conv_block(32, 64)
        self.block3  = conv_block(64, 128)
        self.gap     = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        x = self.flatten(x)
        x = self.dropout(x)
        return self.fc(x)


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    """Dimuat sekali saja, lalu disimpan di cache untuk semua pengguna."""
    model = ECG1DCNN(in_channels=1, num_classes=len(CLASSES))
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)   # server tidak punya GPU
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict(model, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """X: (N, 187) -> probabilitas softmax (N, 5)."""
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32).unsqueeze(1)   # (B, 187) -> (B, 1, 187)
        out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ data
def parse_csv(file):
    """Format sama seperti mitbih_*.csv: tanpa header, 187 kolom sinyal (+ opsional 1 kolom label)."""
    try:
        df = pd.read_csv(file, header=None)
    except Exception as e:  # noqa: BLE001
        return None, None, f"File tidak bisa dibaca sebagai CSV: {e}"

    if df.shape[1] not in (SIGNAL_LEN, SIGNAL_LEN + 1):
        return None, None, (f"Jumlah kolom {df.shape[1]}. Harus {SIGNAL_LEN} (sinyal saja) "
                            f"atau {SIGNAL_LEN + 1} (sinyal + label), tanpa baris header.")
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        return None, None, "Ada nilai kosong atau bukan angka. Pastikan file tidak memiliki baris header."

    X = df.iloc[:, :SIGNAL_LEN].to_numpy(dtype=np.float32)
    y = None
    if df.shape[1] == SIGNAL_LEN + 1:
        y = df.iloc[:, SIGNAL_LEN].to_numpy().astype(np.int64)
        if not np.isin(y, range(len(CLASSES))).all():
            return None, None, "Kolom terakhir (label) harus berisi angka 0–4."
    return X, y, None


@st.cache_data
def load_samples():
    X, y, err = parse_csv(SAMPLE_PATH)
    return X, y, err


# ------------------------------------------------------------------ grafik
def waveform_chart(signal: np.ndarray, color: str):
    df = pd.DataFrame({"Waktu (detik)": np.arange(SIGNAL_LEN) / FS, "Amplitudo": signal})
    return (alt.Chart(df).mark_line(color=color, strokeWidth=2)
            .encode(x=alt.X("Waktu (detik):Q"),
                    y=alt.Y("Amplitudo:Q", scale=alt.Scale(domain=[0, 1.05])),
                    tooltip=[alt.Tooltip("Waktu (detik):Q", format=".3f"), alt.Tooltip("Amplitudo:Q", format=".3f")])
            .properties(height=320, title="Sinyal EKG (1 detak, 187 titik)"))


def prob_chart(probs: np.ndarray, pred: int):
    df = pd.DataFrame({
        "Kelas": LABELS,
        "Probabilitas (%)": probs * 100,
        "warna": [c["warna"] if i == pred else "#c9c9c9" for i, c in enumerate(CLASSES)],
        "teks": [f"{p * 100:.2f}%" for p in probs],
    })
    base = alt.Chart(df).encode(
        y=alt.Y("Kelas:N", sort=LABELS, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 115])),
        tooltip=["Kelas", alt.Tooltip("Probabilitas (%):Q", format=".2f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color("warna:N", scale=None))
    text = base.mark_text(align="left", dx=4).encode(text="teks:N")
    return (bars + text).properties(height=320, title="Probabilitas Softmax per Kelas")


def show_result(signal: np.ndarray, probs: np.ndarray, actual=None):
    pred = int(probs.argmax())
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediksi", LABELS[pred])
    c2.metric("Keyakinan", f"{probs[pred] * 100:.2f}%")
    c3.metric("Label aktual", LABELS[actual] if actual is not None else "—")

    if actual is not None:
        if actual == pred:
            st.success("✅ Prediksi BENAR")
        else:
            st.error(f"❌ Prediksi SALAH — seharusnya {LABELS[actual]}")
    if probs[pred] < 0.6:
        st.warning("Keyakinan model di bawah 60%: model ragu pada detak ini.")

    left, right = st.columns([1.6, 1])
    color = CLASSES[actual if actual is not None else pred]["warna"]
    left.altair_chart(waveform_chart(signal, color), width="stretch")
    right.altair_chart(prob_chart(probs, pred), width="stretch")
    st.caption(f"**{CLASSES[pred]['kode']} — {CLASSES[pred]['nama']}:** {CLASSES[pred]['info']}")


# ------------------------------------------------------------------ halaman
if not MODEL_PATH.exists():
    st.error(f"File model `{MODEL_PATH.name}` tidak ditemukan. Letakkan file ini satu folder dengan app.py.")
    st.stop()
model = load_model()

with st.sidebar:
    st.header("🫀 Tentang Model")
    st.markdown("**ECG1DCNN**: 1D-CNN dengan 3 blok konvolusi (32 → 64 → 128 filter), "
                "dilatih pada dataset MIT-BIH Arrhythmia.")
    st.markdown("**Hasil pada data uji (21,892 detak):**")
    for k, v in TEST_METRICS.items():
        st.markdown(f"- {k}: **{v}**")
    st.markdown("**Kelas:**")
    for c in CLASSES:
        st.markdown(f"<span style='color:{c['warna']}'>●</span> **{c['kode']}** — {c['nama']}",
                    unsafe_allow_html=True)
    st.divider()
    st.caption("⚠️ Proyek akademik. Bukan alat diagnosis medis.")

st.title("Klasifikasi Detak Jantung EKG dengan 1D-CNN")
st.write("Model membaca **satu detak jantung** (187 titik sinyal EKG, ±1.5 detik) "
         "lalu menebak jenis detaknya ke dalam 5 kelas.")

tab_demo, tab_upload, tab_info = st.tabs(["🔍 Coba Contoh Data", "📤 Upload CSV", "ℹ️ Cara Kerja"])

# ---------- Tab 1: contoh data dari mitbih_test.csv
with tab_demo:
    if not SAMPLE_PATH.exists():
        st.info(f"File `{SAMPLE_PATH.name}` tidak ada, jadi contoh data tidak tersedia. Gunakan tab Upload CSV.")
    else:
        X_s, y_s, err = load_samples()
        if err:
            st.error(f"`{SAMPLE_PATH.name}` bermasalah: {err}")
        else:
            st.write(f"Contoh data diambil dari **mitbih_test.csv** ({len(X_s)} detak), "
                     "yaitu data yang tidak pernah dilihat model saat training.")
            col_a, col_b = st.columns([2, 1])
            pilihan = col_a.selectbox("Pilih kelas contoh", ["Semua kelas"] + LABELS)
            col_b.write(""); col_b.write("")
            acak = col_b.button("🎲 Ambil detak acak", type="primary", width="stretch")

            pool = np.arange(len(X_s)) if pilihan == "Semua kelas" else np.where(y_s == LABELS.index(pilihan))[0]
            if len(pool) == 0:
                st.warning("Tidak ada contoh untuk kelas ini.")
            else:
                if acak or st.session_state.get("demo_pool") != pilihan or "demo_idx" not in st.session_state:
                    st.session_state["demo_idx"] = int(np.random.choice(pool))
                    st.session_state["demo_pool"] = pilihan
                idx = st.session_state["demo_idx"]
                st.caption(f"Sampel ke-{idx}")
                show_result(X_s[idx], predict(model, X_s[idx:idx + 1])[0], int(y_s[idx]))

# ---------- Tab 2: upload CSV sendiri
with tab_upload:
    st.write(f"Format sama seperti file dataset: **tanpa header**, setiap baris = 1 detak, "
             f"**{SIGNAL_LEN} kolom** sinyal (nilai 0–1). Boleh ditambah kolom ke-{SIGNAL_LEN + 1} "
             "berisi label 0–4 untuk menghitung akurasi.")
    up = st.file_uploader("Upload file CSV", type=["csv"])
    if up is not None:
        X_u, y_u, err = parse_csv(up)
        if err:
            st.error(err)
        else:
            with st.spinner(f"Memprediksi {len(X_u):,} detak..."):
                P_u = predict(model, X_u)
            pred_u = P_u.argmax(1)

            res = pd.DataFrame({"Baris": np.arange(len(X_u)),
                                "Prediksi": [LABELS[p] for p in pred_u],
                                "Keyakinan (%)": (P_u.max(1) * 100).round(2)})
            if y_u is not None:
                res["Aktual"] = [LABELS[a] for a in y_u]
                res["Benar?"] = np.where(pred_u == y_u, "✅", "❌")
                m1, m2, m3 = st.columns(3)
                m1.metric("Jumlah detak", f"{len(X_u):,}")
                m2.metric("Akurasi", f"{(pred_u == y_u).mean() * 100:.2f}%")
                m3.metric("Prediksi salah", f"{int((pred_u != y_u).sum()):,}")
            else:
                st.metric("Jumlah detak", f"{len(X_u):,}")

            st.dataframe(res, width="stretch", hide_index=True, height=280)
            st.download_button("⬇️ Download hasil prediksi (CSV)", res.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi_ecg.csv", mime="text/csv")

            st.subheader("Detail per detak")
            row = st.number_input("Nomor baris", min_value=0, max_value=len(X_u) - 1, value=0, step=1)
            show_result(X_u[row], P_u[row], int(y_u[row]) if y_u is not None else None)

# ---------- Tab 3: penjelasan singkat
with tab_info:
    st.markdown("""
**Alur prediksi**

1. Sinyal 1 detak (187 angka) diubah bentuknya menjadi tensor `(1, 1, 187)`, yaitu batch × channel × panjang.
2. Tiga blok konvolusi (`Conv1d → BatchNorm1d → ReLU → MaxPool1d(2)`) mengekstrak pola bentuk gelombang.
3. Global Average Pooling merangkum 128 pola menjadi 128 angka.
4. Lapisan `Linear(128 → 5)` menghasilkan skor tiap kelas, lalu **softmax** mengubahnya menjadi probabilitas.
5. Kelas dengan probabilitas tertinggi menjadi prediksi.
""")
    st.table(pd.DataFrame({
        "Layer": ["Input", "Blok 1", "Blok 2", "Blok 3", "Global Avg Pool + Flatten", "Dropout(0.3)", "Linear"],
        "Output (channel, panjang)": ["(1, 187)", "(32, 93)", "(64, 46)", "(128, 23)", "(128)", "(128)", "(5)"],
    }))
    st.markdown("**Catatan:** model paling akurat untuk kelas N, Q, dan V. Kelas S dan F lebih sering keliru "
                "karena datanya sedikit dan bentuknya mirip detak normal.")
