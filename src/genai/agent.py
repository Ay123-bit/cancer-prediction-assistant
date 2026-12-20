"""Ollama agent (free, local). Pehle: ollama pull qwen2.5:3b"""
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
