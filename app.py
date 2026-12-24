import html
import json
import os
from pathlib import Path

import altair as alt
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
LINKS = {
    "GitHub": "https://github.com/mahardikaa15/goemotions-streamlit",
    "Codeocean (DOI)": "https://doi.org/10.24433/CO.5293637.v1",
    "Hugging Face": "https://huggingface.co/melatimahardika/goemotions-emoberta-base",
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

SENT_OF = {e: s for s, members in SENTIMENT.items() for e in members}
SENT_COLOR = {"positive": "#22c55e", "negative": "#ef4444", "ambiguous": "#f59e0b", "neutral": "#94a3b8"}
SENT_LABEL = {"positive": "Positif", "negative": "Negatif", "ambiguous": "Ambigu", "neutral": "Netral"}
SENT_EMOJI = {"positive": "😊", "negative": "😞", "ambiguous": "🤔", "neutral": "😐"}
EKMAN_STYLE = {"anger": ("😠", "#ef4444", "Marah"), "disgust": ("🤢", "#84cc16", "Jijik"), "fear": ("😨", "#a855f7", "Takut"),
               "joy": ("😄", "#f59e0b", "Senang"), "sadness": ("😢", "#3b82f6", "Sedih"),
               "surprise": ("😲", "#06b6d4", "Terkejut"), "neutral": ("😐", "#94a3b8", "Netral")}
EMOJI = {"admiration": "🤩", "amusement": "😂", "anger": "😡", "annoyance": "😒", "approval": "👍", "caring": "🤗",
         "confusion": "😕", "curiosity": "🧐", "desire": "😍", "disappointment": "😞", "disapproval": "👎",
         "disgust": "🤢", "embarrassment": "😳", "excitement": "🎉", "fear": "😨", "gratitude": "🙏", "grief": "😭",
         "joy": "😄", "love": "❤️", "nervousness": "😰", "optimism": "🌟", "pride": "😌", "realization": "💡",
         "relief": "😮‍💨", "remorse": "😔", "sadness": "😢", "surprise": "😲", "neutral": "😐"}
EXAMPLES = [("🙏 Syukur", "Thank you so much, this really made my day!"),
            ("😤 Kesal", "I can't believe they cancelled it again, so annoying."),
            ("🤔 Bingung", "Wait, what? I have no idea what you mean."),
            ("😢 Sedih", "My dog passed away last week and I miss him.")]

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 980px;}
.hero {background: linear-gradient(135deg,#6366f1 0%,#a855f7 50%,#ec4899 100%); border-radius: 22px;
       padding: 1.8rem 2rem; color: #fff; margin-bottom: 1.2rem; box-shadow: 0 10px 30px rgba(168,85,247,.28);}
.hero h1 {color:#fff; margin:0; padding:0; font-size: 2.1rem; line-height:1.2;}
.hero p {color: rgba(255,255,255,.92); margin:.45rem 0 .9rem 0; font-size: 1.02rem;}
.pill {display:inline-block; background: rgba(255,255,255,.2); border:1px solid rgba(255,255,255,.35);
       border-radius:999px; padding:.22rem .8rem; margin:0 .4rem .3rem 0; font-size:.85rem; font-weight:600;}
.card {border:1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.08); border-radius:18px; padding:1.1rem 1.3rem;}
.quote {border-left:4px solid #a855f7; background: rgba(168,85,247,.08); border-radius:10px; padding:.7rem 1rem;
        font-style: italic; margin-bottom:1rem;}
.top {display:flex; align-items:center; gap:1.2rem;}
.top .emo {font-size:3.6rem; line-height:1;}
.top .name {font-size:1.7rem; font-weight:800; text-transform:capitalize;}
.top .sub {opacity:.75; font-size:.9rem;}
.bar {height:10px; border-radius:99px; background: rgba(128,128,128,.25); overflow:hidden; margin-top:.35rem;}
.bar > div {height:100%; border-radius:99px;}
.chip {display:inline-block; padding:.38rem .9rem; border-radius:999px; font-weight:700; margin:.18rem .25rem .18rem 0;
       color:#fff; font-size:.95rem; text-transform:capitalize;}
.row {display:flex; justify-content:space-between; font-size:.9rem; margin-top:.55rem;}
.tile {border:1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.08); border-radius:16px;
       padding:.9rem .6rem; text-align:center;}
.tile .e {font-size:1.7rem;} .tile .n {font-weight:700; margin-top:.15rem;} .tile .v {font-size:1.35rem; font-weight:800;}
.foot {text-align:center; opacity:.8; font-size:.88rem; margin-top:2rem;}
.foot a {text-decoration:none; font-weight:600;}
h2, h3 {margin-top:1.4rem;}
</style>
"""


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
    return {g: float(max(p[e] for e in members)) for g, members in groups.items()}


st.set_page_config(page_title="Deteksi Emosi GoEmotions", page_icon="🎭", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    model_name = st.selectbox("Model", list(MODELS), help="Hanya satu model dimuat pada satu waktu.")
    tok, model, thr_default = load(source(model_name))
    thr = st.slider("Ambang keputusan (threshold)", 0.05, 0.95, round(thr_default, 2), 0.05, key=f"thr_{model_name}",
                    help="Emosi dengan probabilitas di atas ambang ini dianggap terdeteksi. "
                         "Nilai awal adalah ambang terbaik dari data dev.")
    topn = st.slider("Jumlah emosi pada grafik", 5, 28, 12)
    st.divider()
    st.caption("Model dilatih pada GoEmotions (Demszky et al., 2020) untuk klasifikasi emosi multi-label dengan 28 kelas.")

st.markdown(
    f"""<div class="hero"><h1>🎭 Deteksi Emosi pada Komentar</h1>
<p>Masukkan komentar berbahasa Inggris, lalu model membaca emosi di baliknya, bisa lebih dari satu sekaligus.</p>
<span class="pill">🤖 {model_name}</span><span class="pill">🏷️ 28 emosi</span><span class="pill">📚 GoEmotions</span>
<span class="pill">🎯 threshold {thr:.2f}</span></div>""", unsafe_allow_html=True)

if "teks" not in st.session_state:
    st.session_state.teks = EXAMPLES[0][1]
st.markdown("**Coba contoh cepat**")
for (label, ex), c in zip(EXAMPLES, st.columns(len(EXAMPLES))):
    if c.button(label, width="stretch"):
        st.session_state.teks = ex

text = st.text_area("Komentar", key="teks", height=110, placeholder="Tulis komentar dalam bahasa Inggris...")
go = st.button("🔍 Analisis", type="primary", width="stretch")

if go:
    if not text.strip():
        st.warning("Tulis komentar terlebih dahulu.")
    else:
        probs = predict(tok, model, text)
        order = np.argsort(-probs)
        hit = [(EMOTIONS[i], float(probs[i])) for i in order if probs[i] >= thr]
        below = not hit
        if below:
            hit = [(EMOTIONS[int(order[0])], float(probs[order[0]]))]

        st.markdown(f'<div class="quote">“{html.escape(text.strip())}”</div>', unsafe_allow_html=True)
        left, right = st.columns([1, 1.25], gap="large")

        with left:
            top_e, top_p = hit[0]
            color = SENT_COLOR[SENT_OF[top_e]]
            st.markdown(
                f"""<div class="card"><div class="top"><div class="emo">{EMOJI[top_e]}</div><div>
<div class="sub">Emosi utama</div><div class="name">{top_e}</div>
<div class="sub">{SENT_LABEL[SENT_OF[top_e]]} · keyakinan {top_p:.0%}</div></div></div>
<div class="bar"><div style="width:{top_p*100:.0f}%; background:{color};"></div></div></div>""",
                unsafe_allow_html=True)
            st.markdown("**Semua emosi terdeteksi**")
            if below:
                st.info("Tidak ada emosi di atas ambang; ditampilkan emosi dengan probabilitas tertinggi.")
            st.markdown("".join(
                f'<span class="chip" style="background:{SENT_COLOR[SENT_OF[e]]};">{EMOJI[e]} {e} · {p:.0%}</span>'
                for e, p in hit), unsafe_allow_html=True)

        with right:
            st.markdown("**Probabilitas per emosi**")
            df = pd.DataFrame({"emosi": EMOTIONS, "probabilitas": probs})
            df["kelompok"] = df.emosi.map(lambda e: SENT_LABEL[SENT_OF[e]])
            df["label"] = df.emosi.map(lambda e: f"{EMOJI[e]} {e}")
            df = df.sort_values("probabilitas", ascending=False)
            scale = alt.Scale(domain=[SENT_LABEL[k] for k in SENT_COLOR], range=list(SENT_COLOR.values()))
            bars = alt.Chart(df.head(topn)).mark_bar(cornerRadiusEnd=6).encode(
                x=alt.X("probabilitas:Q", scale=alt.Scale(domain=[0, 1]), title=None),
                y=alt.Y("label:N", sort="-x", title=None),
                color=alt.Color("kelompok:N", scale=scale, legend=alt.Legend(title="Kelompok", orient="bottom")),
                tooltip=["emosi", alt.Tooltip("probabilitas:Q", format=".1%"), "kelompok"])
            rule = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(strokeDash=[5, 4], color="#a855f7", size=2).encode(x="x:Q")
            st.altair_chart((bars + rule).properties(height=max(220, 26 * min(topn, 28))), width="stretch")
            st.caption("Garis putus-putus ungu = ambang keputusan.")

        st.markdown("### 🎨 Ringkasan kelompok")
        sc = group_scores(probs, SENTIMENT)
        for (k, v), c in zip(sc.items(), st.columns(4)):
            c.markdown(f'<div class="tile"><div class="e">{SENT_EMOJI[k]}</div><div class="n">{SENT_LABEL[k]}</div>'
                       f'<div class="v" style="color:{SENT_COLOR[k]};">{v:.0%}</div></div>', unsafe_allow_html=True)

        st.markdown("**Kelompok Ekman (7 emosi dasar)**")
        ek = sorted(group_scores(probs, EKMAN).items(), key=lambda x: -x[1])
        st.markdown('<div class="card">' + "".join(
            f'<div class="row"><span>{EKMAN_STYLE[k][0]} {EKMAN_STYLE[k][2]}</span><b>{v:.0%}</b></div>'
            f'<div class="bar"><div style="width:{v*100:.0f}%; background:{EKMAN_STYLE[k][1]};"></div></div>'
            for k, v in ek) + "</div>", unsafe_allow_html=True)

        with st.expander("📋 Tabel semua 28 probabilitas"):
            st.dataframe(df[["emosi", "kelompok", "probabilitas"]].reset_index(drop=True), width="stretch",
                         column_config={"probabilitas": st.column_config.ProgressColumn(
                             "probabilitas", min_value=0.0, max_value=1.0, format="%.3f")})

st.markdown('<div class="foot">' + " · ".join(f'<a href="{u}" target="_blank">{n}</a>' for n, u in LINKS.items())
            + "<br>Melati Mahardika · Informatika, Universitas Muhammadiyah Malang</div>", unsafe_allow_html=True)
