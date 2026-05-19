import base64
import io
import json
import os
import sys
from pathlib import Path

import httpx
import torch
import torchvision.transforms as transforms
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.settings import CHECKPOINT_DIR
from src.models.cnn_se import Model


# ── SETUP ─────────────────────────────────────────────────────────────────────

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── LOAD TUMOR MODEL ─────────────────────────────────────────────────────────-

model = Model(num_classes=4)
model_path = Path(os.getenv("MODEL_PATH", str(CHECKPOINT_DIR / "best_model.pth")))
try:
    state = torch.load(
        str(model_path),
        map_location=device,
    )
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    print(f"✅ Tumor model loaded on {device}")
except FileNotFoundError:
    raise RuntimeError(f"❌ Model checkpoint not found: {model_path}")
except Exception as e:
    raise RuntimeError(f"❌ Failed to load model: {e}")

model.to(device)
model.eval()

# ── GROQ — LLAMA 3.2 VISION MRI VALIDATOR ─────────────────────────────────---
#
#  Set GROQ_API_KEY in your environment (https://console.groq.com)
#
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


async def is_mri_image(image_bytes: bytes) -> tuple[bool, str]:
    if not GROQ_API_KEY or GROQ_API_KEY == "YOUR_GROQ_API_KEY":
        return False, "GROQ_API_KEY is not set in the environment."

    # Resize to max 1024px and convert to JPEG — Groq requirement
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
    data_url = f"data:image/jpeg;base64,{b64}"

    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "temperature": 0,
        "max_tokens": 60,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Is this image a brain MRI scan? "
                            "(T1, T2, FLAIR, axial, coronal, sagittal — all count.) "
                            "Reply ONLY with JSON, no markdown:\n"
                            '{"is_mri": true}  OR  {"is_mri": false, "reason": "one short sentence"}'
                        ),
                    },
                ],
            }
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if response.status_code != 200:
            print(f"⚠ Groq error {response.status_code}: {response.text}")
            return True, ""  # allow through on API error

        text = (
            response.json()["choices"][0]["message"]["content"]
            .strip()
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )
        print(f"✅ Groq says: {text}")
        result = json.loads(text)

        if result.get("is_mri"):
            return True, ""
        return False, result.get("reason", "Not a brain MRI scan.")

    except Exception as e:
        import traceback
        print(f"⚠ MRI validation error: {e}")
        traceback.print_exc()
        return True, ""  # allow through on exception


# ── FASTAPI APP ───────────────────────────────────────────────────────────────

app = FastAPI(title="NeuroScan — Tumor Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "classes": CLASS_NAMES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    # MRI validation via Groq Llama Vision
    is_valid, reason = await is_mri_image(contents)
    if not is_valid:
        raise HTTPException(status_code=422, detail=f"NOT_MRI: {reason}")

    # Tumor classification with your model
    tensor = TRANSFORM(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    probs_list = probs.cpu().tolist()
    pred_idx   = int(probs.argmax())
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    return JSONResponse({
        "predicted_class": pred_class,
        "confidence":      round(confidence, 4),
        "probabilities": {
            cls: round(float(p), 4)
            for cls, p in zip(CLASS_NAMES, probs_list)
        },
    })


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
