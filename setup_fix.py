from pathlib import Path

files = {}

files["requirements_genai.txt"] = r'''streamlit
SpeechRecognition
gTTS
ollama
requests
scipy
matplotlib
pandas
joblib
scikit-learn
'''

files["src/genai/tools.py"] = r'''"""Agent ke tools: prediction, explanation, image report.
Advanced best model mile to wahi use hota hai, warna basic best_model."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import MODELS_DIR, METRICS_DIR, DATA_PROCESSED, PLOTS_DIR, TARGET_COL

_adv = MODELS_DIR / "advanced_best_model.pkl"
_model = joblib.load(_adv if _adv.exists() else MODELS_DIR / "best_model.pkl")

MODEL_NAME, THRESHOLD = "best_model (basic)", 0.5
_sum = METRICS_DIR / "advanced_summary.json"
if _adv.exists() and _sum.exists():
    with open(_sum, encoding="utf-8") as _f:
        _s = json.load(_f)
    MODEL_NAME, THRESHOLD = _s["best_model"], _s["chosen_threshold"]

_train = pd.read_csv(DATA_PROCESSED / "train.csv").drop(columns=TARGET_COL)
_test = pd.read_csv(DATA_PROCESSED / "test.csv")


def _patient(idx: int) -> pd.DataFrame:
    return _test.drop(columns=TARGET_COL).iloc[[idx]]


def predict_patient(test_index: int) -> dict:
    X = _patient(test_index)
    p = float(_model.predict_proba(X)[0, 1])
    risk = "HIGH" if p >= 0.7 else "MODERATE" if p >= THRESHOLD else "LOW"
    return {"test_index": test_index, "p_cancer": round(p, 3), "risk": risk,
            "model": MODEL_NAME, "threshold_used": round(THRESHOLD, 2),
            "actual_label": "Cancer" if _test[TARGET_COL].iloc[test_index] == 1 else "Healthy"}


def explain_patient(test_index: int, top_n: int = 5) -> dict:
    """Patient ke kaun se features training average se sabse zyada alag hain (z-score).
    Ye 'unusual values' hain, cause nahi."""
    X = _patient(test_index).iloc[0]
    z = ((X - _train.mean()) / _train.std()).sort_values(key=abs, ascending=False)
    return {"most_unusual_features": {k: round(float(v), 2) for k, v in z.head(top_n).items()}}


def make_report_image(test_index: int) -> dict:
    pred = predict_patient(test_index)
    z = pd.Series(explain_patient(test_index, 8)["most_unusual_features"]).sort_values()
    color = {"HIGH": "crimson", "MODERATE": "orange", "LOW": "seagreen"}[pred["risk"]]

    fig, ax = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [1, 3]})
    ax[0].barh([0], [pred["p_cancer"] * 100], color=color)
    ax[0].barh([0], [100], color="lightgray", alpha=.4)
    ax[0].set_xlim(0, 100); ax[0].set_yticks([])
    ax[0].set_title(f"Patient #{test_index}: P(cancer) = {pred['p_cancer']*100:.1f}%  |  Risk: {pred['risk']}\n"
                    f"Model: {MODEL_NAME}", fontsize=10)
    ax[1].barh(z.index, z.values, color=np.where(z.values > 0, "tomato", "steelblue"))
    ax[1].axvline(0, c="k", lw=.8)
    ax[1].set(title="Most unusual features (z-score vs training avg)", xlabel="Std deviations")
    fig.text(0.5, 0.01, "Educational project only - not a medical diagnosis.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    path = PLOTS_DIR / f"report_patient_{test_index}.png"
    fig.savefig(path, dpi=130); plt.close(fig)
    return {"image_path": str(path), "note": "Image bana di gayi hai"}


TOOL_FUNCS = {"predict_patient": predict_patient,
              "explain_patient": explain_patient,
              "make_report_image": make_report_image}

_idx = {"test_index": {"type": "integer", "minimum": 0, "maximum": len(_test) - 1,
                       "description": f"Test set patient row number (0 se {len(_test)-1})"}}
TOOLS = [
    {"name": "predict_patient", "description": "Patient ka cancer probability aur risk level nikalta hai.",
     "input_schema": {"type": "object", "properties": _idx, "required": ["test_index"]}},
    {"name": "explain_patient", "description": "Patient ke sabse unusual features batata hai.",
     "input_schema": {"type": "object", "properties": {**_idx, "top_n": {"type": "integer"}},
                      "required": ["test_index"]}},
    {"name": "make_report_image", "description": "Patient ka visual risk report card (PNG image) banata hai.",
     "input_schema": {"type": "object", "properties": _idx, "required": ["test_index"]}},
]
'''

files["genai_app.py"] = r'''"""GenAI app:  streamlit run genai_app.py"""
import streamlit as st
from src.genai.agent import run_agent
from src.genai.voice import speech_to_text, text_to_speech
from src.genai.vision import describe_image
from src.genai.imagegen import generate_image
from src.genai import tools

st.set_page_config(page_title="Cancer Prediction Agent", page_icon="🩺", layout="centered")
st.title("🩺 Cancer Prediction Agent")
st.caption("Educational project only, not a medical diagnosis tool.")

# ---------- sidebar: sirf settings ----------
lang = st.sidebar.selectbox("Language", ["Hindi", "English"])
stt_lang, tts_lang = ("hi-IN", "hi") if lang == "Hindi" else ("en-IN", "en")
speak = st.sidebar.toggle("🔊 Jawab bolkar sunao", value=False)
st.sidebar.info(f"Model: **{tools.MODEL_NAME}**\n\nThreshold: **{tools.THRESHOLD:.2f}**")
if st.sidebar.button("🗑️ Chat saaf karo"):
    st.session_state.clear()
    st.rerun()

ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("chat", [])      # dicts: role, text, images, audio


def add(role, text, images=None, audio=None):
    ss.chat.append({"role": role, "text": text, "images": images or [], "audio": audio})


tab_chat, tab_vision, tab_gen = st.tabs(["💬 Chat / Voice", "🖼️ Image samjho", "🎨 Image banao"])

# ---------- TAB 1: chat (agent + advanced model) ----------
with tab_chat:
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.write(m["text"])
            for im in m["images"]:
                st.image(im)
            if m["audio"]:
                st.audio(m["audio"])          # autoplay nahi, player se rok sakte ho

    query = None
    audio = st.audio_input("🎤 Bolo (e.g. 'patient 3 ka risk batao')")
    if audio is not None and audio.file_id != ss.get("last_audio"):
        ss.last_audio = audio.file_id
        try:
            query = speech_to_text(audio.getvalue(), stt_lang)
        except Exception as e:
            st.error(f"Awaaz samajh nahi aayi: {e}")
    query = st.chat_input("Ya yahan type karo...") or query

    if query:
        add("user", query)
        try:
            with st.spinner("Agent soch raha hai..."):
                answer, images = run_agent(query, ss.history)
        except Exception as e:
            answer, images = f"⚠️ Error: {e} (Ollama chal raha hai? Model pull hua?)", []
        speech = None
        if speak:
            try:
                speech = text_to_speech(answer[:300], tts_lang)
            except Exception:
                pass
        add("assistant", answer, images, speech)
        st.rerun()

# ---------- TAB 2: image samjho (agent se bilkul alag) ----------
with tab_vision:
    up = st.file_uploader("PNG / JPG", type=["png", "jpg", "jpeg"], key="vis_up")
    q = st.text_input("Image ke baare me sawal", "Is image me kya hai? Text ya numbers ho to padho.")
    if up is not None:
        st.image(up, width=300)
        if st.button("🔍 Analyze"):
            with st.spinner("Image dekh raha hoon..."):
                try:
                    st.write(describe_image(up.getvalue(), q, lang))
                except Exception as e:
                    st.error(f"Error: {e} (ollama pull gemma3:4b kiya?)")

# ---------- TAB 3: image banao ----------
with tab_gen:
    p = st.text_area("Kya banana hai? (English me best)",
                     placeholder="educational illustration of a healthy cell and a cancer cell")
    if st.button("🎨 Generate") and p.strip():
        with st.spinner("Image ban rahi hai (30-60 sec)..."):
            res = generate_image(p.strip())
        if "image_path" in res:
            st.image(res["image_path"])
            st.caption("AI illustration hai, medical data nahi.")
        else:
            st.error(res["error"])
'''

for rel, content in files.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("written:", rel)

print("\nFix files ban gayi!")
print("1) pip install -r requirements_genai.txt")
print("2) python advanced_main.py   (agar advanced_best_model.pkl nahi bana hai)")
print("3) Streamlit band karo (Ctrl+C), phir: streamlit run genai_app.py")