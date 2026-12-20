from pathlib import Path

files = {}

files["genai_app.py"] = r'''"""Cancer Prediction Assistant (simple UI):  streamlit run genai_app.py"""
import streamlit as st
from src.genai.agent import run_agent
from src.genai.voice import speech_to_text, text_to_speech
from src.genai.vision import describe_image
from src.genai.imagegen import generate_image
from src.genai import tools

st.set_page_config(page_title="Cancer Prediction Assistant", page_icon="🩺", layout="centered")

ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("chat", [])        # dicts: role, text, images, audio

MODEL_NAME = getattr(tools, "MODEL_NAME", "basic model")
THRESHOLD = getattr(tools, "THRESHOLD", 0.5)
N_PATIENTS = len(tools._test)


def add(role, text, images=None, audio=None):
    ss.chat.append({"role": role, "text": text, "images": images or [], "audio": audio})


# ================= SIDEBAR: sirf settings =================
st.sidebar.header("⚙️ Settings")
lang = st.sidebar.selectbox("Language", ["Hindi", "English"])
stt_lang, tts_lang = ("hi-IN", "hi") if lang == "Hindi" else ("en-IN", "en")
speak = st.sidebar.toggle("🔊 Jawab bolkar sunao", value=False,
                          help="ON karoge to har jawab ke neeche audio player aayega (play/pause kar sakte ho)")
st.sidebar.info(f"**Model:** {MODEL_NAME}\n\n**Threshold:** {THRESHOLD:.2f}")
if st.sidebar.button("🗑️ Chat saaf karo", use_container_width=True):
    st.session_state.clear()
    st.rerun()

# ================= HEADER =================
st.title("🩺 Cancer Prediction Assistant")
st.caption("Educational project only, not a medical diagnosis tool.")

tab_chat, tab_vision, tab_gen = st.tabs(["💬 Patient Chat", "🖼️ Image samjho", "🎨 Image banao"])

# ================= TAB 1: PATIENT CHAT =================
with tab_chat:
    if not ss.chat:
        st.info("**Kaise use karein**\n\n"
                "1. Neeche patient number chuno\n"
                "2. **Risk batao** ya **Report card** dabao\n"
                "3. Ya sawal type karo, ya **🎤 Bolo** se bolkar poocho")

    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.write(m["text"])
            for im in m["images"]:
                st.image(im)
            if m["audio"]:
                st.audio(m["audio"])

    st.divider()
    st.caption("Patient chuno aur button dabao:")
    c1, c2, c3, c4 = st.columns([1.1, 1.3, 1.3, 1])
    n = c1.number_input("Patient number", min_value=0, max_value=N_PATIENTS - 1, value=3,
                        label_visibility="collapsed")
    quick = None
    if c2.button("🔎 Risk batao", use_container_width=True):
        quick = f"patient number {n} ka risk batao"
    if c3.button("📄 Report card", use_container_width=True):
        quick = f"patient number {n} ka risk batao aur report banao"

    audio_query = None
    with c4.popover("🎤 Bolo", use_container_width=True):
        st.caption("Record dabao, bolo (jaise 'patient 3 ka risk batao'), phir stop dabao.")
        audio = st.audio_input("Record", label_visibility="collapsed")
        if audio is not None and audio.file_id != ss.get("last_audio"):
            ss.last_audio = audio.file_id
            try:
                audio_query = speech_to_text(audio.getvalue(), stt_lang)
            except Exception as e:
                st.error(f"Awaaz samajh nahi aayi: {e}")

    typed = st.chat_input("Ya yahan sawal type karo...")
    query = quick or typed or audio_query

    if query:
        add("user", query)
        try:
            with st.spinner("Soch raha hoon..."):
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

# ================= TAB 2: IMAGE SAMJHO =================
with tab_vision:
    st.write("Koi bhi image (report, lab values, photo) upload karo, main bata dunga usme kya hai.")
    up = st.file_uploader("Image chuno (PNG / JPG)", type=["png", "jpg", "jpeg"], key="vis_up")
    q = st.text_input("Image ke baare me sawal", "Is image me kya hai? Text ya numbers ho to padho.")
    if up is not None:
        st.image(up, width=320)
        if st.button("🔍 Analyze karo", type="primary"):
            with st.spinner("Image dekh raha hoon..."):
                try:
                    st.success(describe_image(up.getvalue(), q, lang))
                except Exception as e:
                    st.error(f"Error: {e} (ollama pull gemma3:4b kiya?)")

# ================= TAB 3: IMAGE BANAO =================
with tab_gen:
    st.write("Describe karo kya banana hai (English me best). Ye sirf illustration hai, medical data nahi.")
    p = st.text_area("Kya banana hai?", height=100,
                     placeholder="educational illustration of a healthy cell and a cancer cell, clean diagram style")
    if st.button("🎨 Image banao", type="primary") and p.strip():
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

print("\nNaya simple UI ban gaya!")
print("Streamlit band karo (Ctrl+C), phir: streamlit run genai_app.py")
