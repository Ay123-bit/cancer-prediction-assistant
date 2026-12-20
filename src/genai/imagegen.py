"""Image generation: free online service (Pollinations). Sirf illustration ke liye."""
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
