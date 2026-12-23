import json, os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---- Pengaturan: repo model di Hugging Face (bisa ditimpa lewat Secrets, mis. MODEL_BERT) ----
MODELS = {
    "EmoBERTa-base": ("MODEL_EMOBERTA", "melatimahardika/goemotions-emoberta-base"),
    "RoBERTa-base": ("MODEL_ROBERTA", "melatimahardika/goemotions-roberta-base"),
    "BERT-base": ("MODEL_BERT", "melatimahardika/goemotions-bert-base"),
}
MAX_LEN = 64

EMOTIONS = """admiration amusement anger annoyance approval caring confusion curiosity desire
disappointment disapproval disgust embarrassment excitement fear gratitude grief joy love
nervousness optimism pride realization relief remorse sadness surprise neutral""".split()
POSITIVE = "admiration amusement approval caring desire excitement gratitude joy love optimism pride relief".split()
AMBIGUOUS = "realization surprise curiosity confusion".split()
NEGATIVE = "anger annoyance disappointment disapproval disgust embarrassment fear grief nervousness remorse sadness".split()
EKMAN = {"anger": ["anger", "annoyance", "disapproval"], "disgust": ["disgust"], "fear": ["fear", "nervousness"],
         "joy": POSITIVE, "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
         "surprise": AMBIGUOUS, "neutral": ["neutral"]}
SENTIMENT = {"positive": POSITIVE, "negative": NEGATIVE, "ambiguous": AMBIGUOUS, "neutral": ["neutral"]}
EXAMPLES = ["Thank you so much, this really made my day!",
            "I can't believe they cancelled it again, so annoying.",
            "Wait, what? I have no idea what you mean.",
            "My dog passed away last week and I miss him."]


def source(name):
    key, default = MODELS[name]
    try:
        return st.secrets[key]
    except Exception:
        return os.environ.get(key, default)


@st.cache_resource(max_entries=1, show_spinner="Memuat model (pertama kali agak lama)...")
def load(src):
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).float().eval()
    meta = Path(src) / "meta.json" if Path(src).is_dir() else Path(hf_hub_download(src, "meta.json"))
    thr = float(np.mean(json.load(open(meta))["thr"]))
    return tok, model, thr


def predict(tok, model, text):
    enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        return torch.sigmoid(model(**enc).logits)[0].numpy()


def group_scores(probs, groups):
    p = dict(zip(EMOTIONS, probs))
    return {g: max(p[e] for e in members) for g, members in groups.items()}


st.set_page_config(page_title="Deteksi Emosi GoEmotions", page_icon="🎭", layout="centered")
st.title("🎭 Deteksi Emosi pada Komentar (GoEmotions)")
st.caption("Klasifikasi emosi multi-label (28 kelas) pada GoEmotions. Pilih model di sidebar, lalu masukkan komentar berbahasa Inggris.")

with st.sidebar:
    st.header("Pengaturan")
    model_name = st.selectbox("Model", list(MODELS), help="Hanya satu model dimuat pada satu waktu.")
    tok, model, thr_default = load(source(model_name))
    thr = st.slider("Ambang keputusan (threshold)", 0.05, 0.95, round(thr_default, 2), 0.05, key=f"thr_{model_name}",
                    help="Emosi dengan probabilitas di atas ambang ini dianggap terdeteksi. "
                         "Nilai awal adalah ambang terbaik dari data dev.")
    topn = st.slider("Jumlah emosi pada grafik", 3, 28, 10)
    st.markdown("Model dilatih pada GoEmotions (Demszky et al., 2020).")

if "teks" not in st.session_state:
    st.session_state.teks = EXAMPLES[0]
cols = st.columns(len(EXAMPLES))
for i, c in enumerate(cols):
    if c.button(f"Contoh {i + 1}", width="stretch"):
        st.session_state.teks = EXAMPLES[i]

text = st.text_area("Komentar", key="teks", height=120)

if st.button("Analisis", type="primary"):
    if not text.strip():
        st.warning("Tulis komentar terlebih dahulu.")
    else:
        probs = predict(tok, model, text)
        hit = [(e, float(p)) for e, p in sorted(zip(EMOTIONS, probs), key=lambda x: -x[1]) if p >= thr]
        if not hit:
            hit = [(EMOTIONS[int(probs.argmax())], float(probs.max()))]
            st.info("Tidak ada emosi di atas ambang; ditampilkan emosi dengan probabilitas tertinggi.")
        st.subheader(f"Emosi terdeteksi ({model_name})")
        st.markdown(" ".join(f"`{e}` ({p:.0%})" for e, p in hit))

        df = pd.DataFrame({"emosi": EMOTIONS, "probabilitas": probs}).sort_values("probabilitas", ascending=False)
        st.subheader("Probabilitas per emosi")
        st.bar_chart(df.head(topn).set_index("emosi"))

        a, b = st.columns(2)
        with a:
            st.markdown("**Kelompok Ekman**")
            st.dataframe(pd.Series(group_scores(probs, EKMAN), name="skor").sort_values(ascending=False).round(3))
        with b:
            st.markdown("**Kelompok sentimen**")
            st.dataframe(pd.Series(group_scores(probs, SENTIMENT), name="skor").sort_values(ascending=False).round(3))
        with st.expander("Semua 28 probabilitas"):
            st.dataframe(df.reset_index(drop=True), width="stretch")
