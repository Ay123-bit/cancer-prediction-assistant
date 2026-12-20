"""Image upload: Ollama vision model se image samjhana."""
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
