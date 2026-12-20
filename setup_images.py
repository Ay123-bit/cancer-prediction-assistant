from pathlib import Path

files = {}

files["src/genai/vision.py"] = r'''"""Image upload: Ollama vision model se image samjhana."""
import os
import ollama

VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "gemma3:4b")


def describe_image(image_bytes: bytes, question: str, language: str = "Hindi") -> str:
    system = ("Tum ek helpful image assistant ho (educational cancer-prediction project). "
              "Image me jo dikh raha hai wo saaf batao. Agar usme text, report ya lab values hain "
              "to jo likha hai wahi padho, kuch apni taraf se mat banao. "
              "Kabhi medical diagnosis mat do; zarurat ho to doctor se milne ko kaho. "
              "Jawab chhota rakho (4-5 vakya). ")
    system += ("Jawab Hindi me Devanagari script me do." if language == "Hindi"
               else "Answer in English.")
    resp = ollama.chat(model=VISION_MODEL, messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": question, "images": [image_bytes]}])
    return resp.message.content or "Image samajh nahi aayi."
'''

files["src/genai/imagegen.py"] = r'''"""Image generation: free online service (Pollinations). Sirf illustration ke liye."""
import time
import urllib.parse
import requests

from src.config import PLOTS_DIR


def generate_image(prompt: str, width: int = 768, height: int = 512) -> dict:
    url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(prompt)
           + f"?width={width}&height={height}&nologo=true&seed={int(time.time())}")
    try:
        r = requests.get(url, timeout=120)
    except requests.RequestException as e:
        return {"error": f"Image service tak pahunch nahi paye: {e}"}
    if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
        return {"error": f"Image service ne image nahi di (status {r.status_code}). Thodi der baad try karo."}
    path = PLOTS_DIR / f"gen_{int(time.time())}.jpg"
    path.write_bytes(r.content)
    return {"image_path": str(path), "note": "AI illustration hai, medical data nahi"}
'''

files["src/genai/agent.py"] = r'''"""Ollama agent (free, local). Pehle: ollama pull qwen2.5:3b"""
import json
import os
import ollama
from src.genai.tools import TOOLS, TOOL_FUNCS
from src.genai.imagegen import generate_image

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

GEN_TOOL = {"name": "generate_image",
            "description": "User ke kehne par AI illustration/image banata hai (sirf concept art, "
                           "medical numbers nahi). prompt English me likho.",
            "input_schema": {"type": "object",
                             "properties": {"prompt": {"type": "string"}},
                             "required": ["prompt"]}}
ALL_TOOLS = TOOLS + [GEN_TOOL]
ALL_FUNCS = {**TOOL_FUNCS, "generate_image": generate_image}

OLLAMA_TOOLS = [{"type": "function",
                 "function": {"name": t["name"], "description": t["description"],
                              "parameters": t["input_schema"]}} for t in ALL_TOOLS]

SYSTEM = """Tum ek breast-cancer prediction project ke assistant ho (educational project).
- Patient ke baare me poochha jaye to predict_patient tool chalao, zarurat ho to
  explain_patient aur make_report_image bhi. Numbers kabhi khud mat banao.
- Koi illustration/tasveer banane ko kahe to generate_image tool chalao.
- Jawab chhota rakho (3-4 vakya). User jis language me bole usi me jawab do;
  Hindi ho to Devanagari me likho.
- Hamesha kaho ki ye medical diagnosis nahi hai, doctor se milna zaroori hai."""

NUM_WORDS = {"zero": 0, "शून्य": 0, "जीरो": 0, "one": 1, "एक": 1, "two": 2, "दो": 2,
             "three": 3, "तीन": 3, "four": 4, "चार": 4, "five": 5, "पांच": 5, "पाँच": 5,
             "six": 6, "छह": 6, "छः": 6, "seven": 7, "सात": 7, "eight": 8, "आठ": 8,
             "nine": 9, "नौ": 9, "ten": 10, "दस": 10}
IMAGE_WORDS = ("report", "image", "card", "रिपोर्ट", "इमेज", "फोटो", "तस्वीर")


def _find_patient_number(text: str):
    found = None
    for tok in text.lower().split():
        tok = tok.strip(".,?!।:;")
        if tok.isdigit():
            found = int(tok)
        elif tok in NUM_WORDS:
            found = NUM_WORDS[tok]
    return found


def _run_tool(name, args, images):
    try:
        out = ALL_FUNCS[name](**args)
    except Exception as e:
        out = {"error": str(e)}
    if isinstance(out, dict) and "image_path" in out:
        images.append(out["image_path"])
    return out


def run_agent(user_text: str, history: list):
    images = []
    msgs = [{"role": "system", "content": SYSTEM}] + history + \
           [{"role": "user", "content": user_text}]
    used_tool = False

    for _ in range(5):
        resp = ollama.chat(model=MODEL, messages=msgs, tools=OLLAMA_TOOLS)
        msg = resp.message
        calls = msg.tool_calls or []
        if not calls:
            break
        used_tool = True
        msgs.append(msg)
        for c in calls:
            out = _run_tool(c.function.name, dict(c.function.arguments), images)
            msgs.append({"role": "tool", "tool_name": c.function.name,
                         "content": json.dumps(out, ensure_ascii=False)})
    else:
        msg = ollama.chat(model=MODEL, messages=msgs).message

    # Fallback: chhota model tool chalana bhool jaye to hum khud chalate hain
    if not used_tool:
        n = _find_patient_number(user_text)
        if n is not None:
            results = {"predict": _run_tool("predict_patient", {"test_index": n}, images),
                       "explain": _run_tool("explain_patient", {"test_index": n}, images)}
            if any(w in user_text.lower() for w in IMAGE_WORDS):
                results["image"] = _run_tool("make_report_image", {"test_index": n}, images)
            msgs.append({"role": "user", "content":
                         "Tool results: " + json.dumps(results, ensure_ascii=False) +
                         "\nIn results ke basis par user ko chhota jawab do."})
            msg = ollama.chat(model=MODEL, messages=msgs).message

    answer = msg.content or "Maaf kijiye, jawab nahi ban paya."
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": answer})
    return answer, images
'''

files["genai_app.py"] = r'''"""GenAI voice agent UI:  streamlit run genai_app.py"""
import streamlit as st
from src.genai.agent import run_agent
from src.genai.voice import speech_to_text, text_to_speech
from src.genai.vision import describe_image
from src.genai.imagegen import generate_image

st.set_page_config(page_title="Cancer Prediction Voice Agent", page_icon="🩺")
st.title("🩺 Cancer Prediction - Voice Agent")
st.caption("Educational project only, not a medical diagnosis tool.")

lang = st.sidebar.selectbox("Language", ["Hindi", "English"])
stt_lang, tts_lang = ("hi-IN", "hi") if lang == "Hindi" else ("en-IN", "en")

if "history" not in st.session_state:
    st.session_state.history, st.session_state.chat = [], []

# ---------------- sidebar: image upload ----------------
st.sidebar.divider()
st.sidebar.subheader("🖼️ Image upload")
up = st.sidebar.file_uploader("PNG / JPG", type=["png", "jpg", "jpeg"])
use_img, analyze = False, False
if up is not None:
    st.sidebar.image(up)
    use_img = st.sidebar.checkbox("Mere sawal is image ke baare me hain", value=True)
    analyze = st.sidebar.button("🔍 Image analyze karo")

# ---------------- sidebar: image generate ----------------
st.sidebar.divider()
st.sidebar.subheader("🎨 Image generate")
gen_prompt = st.sidebar.text_area(
    "Kya banana hai? (English me best)",
    placeholder="educational illustration of a healthy cell and a cancer cell, clean diagram style")
if st.sidebar.button("🎨 Generate") and gen_prompt.strip():
    with st.spinner("Image ban rahi hai (30-60 sec)..."):
        res = generate_image(gen_prompt.strip())
    st.session_state.chat.append(("user", "🎨 " + gen_prompt.strip(), []))
    if "image_path" in res:
        st.session_state.chat.append(
            ("assistant", "Ye lijiye. (AI illustration hai, medical data nahi.)", [res["image_path"]]))
    else:
        st.session_state.chat.append(("assistant", "⚠️ " + res["error"], []))

# ---------------- chat history ----------------
for role, text, imgs in st.session_state.chat:
    with st.chat_message(role):
        st.write(text)
        for im in imgs:
            st.image(im)

# ---------------- input (voice / text / analyze button) ----------------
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
if analyze:
    query = "Is image me kya hai? Agar text ya numbers likhe hain to padho."
use_vision = up is not None and (analyze or use_img)

if query:
    user_imgs = [up.getvalue()] if use_vision else []
    with st.chat_message("user"):
        st.write(query)
        for im in user_imgs:
            st.image(im)
    st.session_state.chat.append(("user", query, user_imgs))
    try:
        with st.spinner("Agent soch raha hai..."):
            if use_vision:
                answer, images = describe_image(up.getvalue(), query, lang), []
            else:
                answer, images = run_agent(query, st.session_state.history)
    except Exception as e:
        answer, images = f"⚠️ Error: {e}  (Ollama chal raha hai? Model pull hua?)", []
    st.session_state.chat.append(("assistant", answer, images))
    with st.chat_message("assistant"):
        st.write(answer)
        for im in images:
            st.image(im)
        try:
            st.audio(text_to_speech(answer[:600], tts_lang), autoplay=True)
        except Exception:
            pass
'''

for rel, content in files.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("written:", rel)

print("\nImage features ready! Ab chalao: streamlit run genai_app.py")