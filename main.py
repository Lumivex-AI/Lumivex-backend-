from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
import requests

app = FastAPI()

# CORS allow (frontend connect kar sake)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later production me specific domain dena
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔥 HuggingFace Model
HUGGINGFACE_API = "https://router.huggingface.co/hf-inference/models/runwayml/stable-diffusion-v1-5"
# ⚠ Apna token yaha paste karo
HF_TOKEN = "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"


@app.post("/generate")
async def generate_image(data: dict):

    prompt = data.get("prompt")

    if not prompt:
        return {"error": "Prompt is required"}

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}"
    }

    response = requests.post(
        HUGGINGFACE_API,
        headers=headers,
        json={"inputs": prompt}
    )

    # Agar API error de
    if response.status_code != 200:
        return {"error": response.text}

    # Image return karo as binary
    return Response(
        content=response.content,
        media_type="image/png"
    )
