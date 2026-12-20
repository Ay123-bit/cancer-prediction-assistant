from pathlib import Path

files = {}

files["requirements_genai.txt"] = r'''anthropic
streamlit
SpeechRecognition
gTTS
matplotlib
pandas
joblib
scikit-learn
'''

files["src/genai/__init__.py"] = ""

files["src/genai/tools.py"] = r'''"""Agent ke tools: prediction, explanation, image report."""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import MODELS_DIR, DATA_PROCESSED, PLOTS_DIR, TARGET_COL

_model = joblib.load(MODELS_DIR / "best_model.pkl")
_train = pd.read_csv(DATA_PROCESSED / "train.csv").drop(columns=TARGET_COL)
_test = pd.read_csv(DATA_PROCESSED / "test.csv")


def _patient(idx: int) -> pd.DataFrame:
    return _test.drop(columns=TARGET_COL).iloc[[idx]]


def predict_patient(test_index: int) -> dict:
    X = _patient(test_index)
    p = float(_model.predict_proba(X)[0, 1])
    risk = "HIGH" if p >= 0.7 else "MODERATE" if p >= 0.4 else "LOW"
    return {"test_index": test_index, "p_cancer": round(p, 3), "risk": risk,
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
    ax[0].set_title(f"Patient #{test_index}: P(cancer) = {pred['p_cancer']*100:.1f}%  |  Risk: {pred['risk']}")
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

files["src/genai/agent.py"] = r'''"""Claude agent: tool-use loop. Environment me ANTHROPIC_API_KEY set karna zaroori hai."""
import json
import os
import anthropic
from src.genai.tools import TOOLS, TOOL_FUNCS

client = anthropic.Anthropic()
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

SYSTEM = """Tum ek breast-cancer prediction project ke assistant ho (educational project).
- Patient ke baare me poochha jaye to pehle predict_patient, phir zarurat ho to explain_patient
  aur make_report_image tools chalao. Kabhi numbers khud mat banao.
- Jawab chhota rakho. User jis language me bole usi me jawab do; Hindi ho to Devanagari me likho
  (taaki voice sahi bole).
- Hamesha clear karo ki ye medical diagnosis nahi hai, doctor se milna zaroori hai."""


def run_agent(user_text: str, history: list):
    history.append({"role": "user", "content": user_text})
    images = []
    while True:
        resp = client.messages.create(model=MODEL, max_tokens=1000, system=SYSTEM,
                                      tools=TOOLS, messages=history)
        history.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text"), images
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                try:
                    out = TOOL_FUNCS[b.name](**b.input)
                except Exception as e:
                    out = {"error": str(e)}
                if isinstance(out, dict) and "image_path" in out:
                    images.append(out["image_path"])
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out)})
        history.append({"role": "user", "content": results})
'''

files["src/genai/voice.py"] = r'''"""Voice: speech -> text (SpeechRecognition) aur text -> speech (gTTS)."""
import io
import speech_recognition as sr
from gtts import gTTS


def speech_to_text(audio_bytes: bytes, language: str = "hi-IN") -> str:
    r = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as src:
        audio = r.record(src)
    return r.recognize_google(audio, language=language)   # internet chahiye


def text_to_speech(text: str, lang: str = "hi") -> bytes:
    buf = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    return buf.getvalue()
'''

files["genai_app.py"] = r'''"""GenAI voice agent UI:  streamlit run genai_app.py"""
import streamlit as st
from src.genai.agent import run_agent
from src.genai.voice import speech_to_text, text_to_speech

st.set_page_config(page_title="Cancer Prediction Voice Agent", page_icon="🩺")
st.title("🩺 Cancer Prediction - Voice Agent")
st.caption("Educational project only, not a medical diagnosis tool.")

lang = st.sidebar.selectbox("Language", ["Hindi", "English"])
stt_lang, tts_lang = ("hi-IN", "hi") if lang == "Hindi" else ("en-IN", "en")

if "history" not in st.session_state:
    st.session_state.history, st.session_state.chat = [], []

for role, text, imgs in st.session_state.chat:
    with st.chat_message(role):
        st.write(text)
        for im in imgs:
            st.image(im)

query = None
audio = st.audio_input("🎤 Bolo (e.g. 'patient number 3 ka risk batao aur report banao')")
if audio is not None and audio.file_id != st.session_state.get("last_audio"):
    st.session_state.last_audio = audio.file_id
    try:
        query = speech_to_text(audio.getvalue(), stt_lang)
    except Exception as e:
        st.error(f"Awaaz samajh nahi aayi: {e}")
typed = st.chat_input("Ya yahan type karo...")
query = typed or query

if query:
    st.session_state.chat.append(("user", query, []))
    with st.spinner("Agent soch raha hai..."):
        answer, images = run_agent(query, st.session_state.history)
    st.session_state.chat.append(("assistant", answer, images))
    st.rerun_needed = True
    with st.chat_message("assistant"):
        st.write(answer)
        for im in images:
            st.image(im)
        st.audio(text_to_speech(answer, tts_lang), autoplay=True)
'''

for rel, content in files.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("written:", rel)

print("\nGenAI files ban gayi!")
print("1) pip install -r requirements_genai.txt")
print("2) set ANTHROPIC_API_KEY=your_key   (Windows CMD)")
print("3) streamlit run genai_app.py")