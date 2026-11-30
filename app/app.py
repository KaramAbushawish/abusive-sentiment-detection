"""Demo: type a sentence, get offensive / not offensive.

Run from the repo root:   streamlit run app/app.py

Uses the fine-tuned XLM-RoBERTa (English + Turkish) if models/xlmr-en-tr exists
(download it from your Google Drive after the Colab run); otherwise it falls back
to the TF-IDF baselines that ship with the repo.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so the saved pipelines can find src.features.TextCleaner

from src.data import light_clean  # noqa: E402

XLMR_DIR = ROOT / "models" / "xlmr-en-tr"
TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
TR_WORDS = {"ve", "bir", "bu", "çok", "ne", "da", "de", "ben", "sen", "için", "mi", "değil", "var", "yok", "amk", "lan"}

EXAMPLES = [
    "You are so stupid, nobody wants you here",
    "This traffic is killing me today",
    "Sen tam bir aptalsın",
    "Bugün hava çok güzel",
]


def guess_lang(text: str) -> str:
    words = set(text.lower().split())
    return "tr" if TR_CHARS.search(text) or len(words & TR_WORDS) >= 1 else "en"


@st.cache_resource
def load_baselines():
    return {lang: joblib.load(ROOT / "models" / f"baseline_{lang}.joblib") for lang in ("en", "tr")}


@st.cache_resource
def load_xlmr():
    if not (XLMR_DIR / "config.json").exists():
        return None
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(XLMR_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(XLMR_DIR).eval()
    return tok, model, torch


def predict_xlmr(text: str) -> float:
    tok, model, torch = load_xlmr()
    with torch.no_grad():
        enc = tok(light_clean(text), truncation=True, max_length=128, return_tensors="pt")
        return float(torch.softmax(model(**enc).logits, dim=-1)[0, 1])


def predict_baseline(text: str, lang: str) -> float:
    pipe = load_baselines()[lang]["pipeline"]
    if hasattr(pipe, "predict_proba"):
        try:
            return float(pipe.predict_proba([text])[0, 1])
        except AttributeError:
            pass
    # Linear SVM has no probabilities: squash its margin into 0..1 for display only.
    return 1 / (1 + math.exp(-2 * float(pipe.decision_function([text])[0])))


st.set_page_config(page_title="Abusive Text Detector", page_icon="🛡️", layout="centered")
st.title("Abusive Sentiment Detection")
st.caption("English and Turkish tweets · Advanced Data Science project · Karam Abushawish & Mohamad Derak")

has_xlmr = load_xlmr() is not None
options = (["XLM-RoBERTa (EN + TR)"] if has_xlmr else []) + ["TF-IDF baseline"]
with st.sidebar:
    model_name = st.radio("Model", options)
    lang_choice = st.radio("Language (baseline only)", ["Auto-detect", "English", "Turkish"])
    if not has_xlmr:
        st.info("XLM-RoBERTa not found in models/xlmr-en-tr. Using the TF-IDF baseline.")

if "text" not in st.session_state:
    st.session_state.text = ""
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex[:22] + ("…" if len(ex) > 22 else ""), use_container_width=True):
        st.session_state.text = ex

text = st.text_area("Write a tweet or a sentence", key="text", height=110)

if st.button("Analyse", type="primary") and text.strip():
    lang = {"English": "en", "Turkish": "tr"}.get(lang_choice) or guess_lang(text)
    if model_name.startswith("XLM"):
        p_off = predict_xlmr(text)
        detail = "XLM-RoBERTa fine-tuned on English + Turkish"
    else:
        p_off = predict_baseline(text, lang)
        b = load_baselines()[lang]
        detail = f"TF-IDF + {b['model']} trained on {'English (OLID)' if lang == 'en' else 'Turkish'}"

    if p_off >= 0.5:
        st.error(f"### Offensive  ({p_off:.0%})")
    else:
        st.success(f"### Not offensive  ({1 - p_off:.0%})")
    st.progress(p_off, text=f"Offensive score: {p_off:.2f}")
    st.caption(f"{detail} · detected language: {lang.upper()}")
