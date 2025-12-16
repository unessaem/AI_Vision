from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import torch
import base64
import os

from training.unet import UNet

app = FastAPI(title="VisionIA - AI Service")  # <-- IMPORTANT: variable doit s'appeler app

DEVICE = "cpu"
IMG_SIZE = 256
MODEL_PATH = os.path.join("models", "unet_best.pth")

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Copy outputs/checkpoints/unet_best.pth to app/models/unet_best.pth"
        )
    m = UNet().to(DEVICE)
    m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    m.eval()
    return m

model = load_model()

def fissure_area_percent(mask01: np.ndarray) -> float:
    total = mask01.size
    fiss = int(mask01.sum())
    return (fiss / total) * 100.0

def severity_from_percent(p: float) -> str:
    if p < 0.5:
        return "Faible"
    if p < 2.0:
        return "Moyen"
    return "Élevé"

@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "img_size": IMG_SIZE}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content = await file.read()
    arr = np.frombuffer(content, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if bgr is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    h0, w0 = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    img = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()

    mask01 = (probs > 0.5).astype(np.uint8)
    mask01_full = cv2.resize(mask01, (w0, h0), interpolation=cv2.INTER_NEAREST)

    p = fissure_area_percent(mask01_full)
    sev = severity_from_percent(p)

    mask_png = (mask01_full * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", mask_png)
    if not ok:
        return JSONResponse({"error": "Failed to encode mask"}, status_code=500)

    mask_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

    return {
        "fissure_area_percent": round(p, 4),
        "severity": sev,
        "mask_png_base64": mask_b64
    }
