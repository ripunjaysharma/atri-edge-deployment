import io
import os
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from PIL import Image

from bench import build_predictor, preprocess

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

VARIANT = os.environ.get("VARIANT", "V5")
MODELS = "/models" if os.path.isdir("/models") else "models"

predict, _, extra = build_predictor(VARIANT, MODELS)
app = FastAPI()


@app.get("/health")
def health():
    return {"variant": VARIANT}


@app.post("/predict")
async def predict_png(request: Request):
    """The request body is the raw bytes of one 32x32 PNG."""
    try:
        picture = Image.open(io.BytesIO(await request.body()))
        picture.load()
    except OSError:
        raise HTTPException(status_code=400, detail="body is not a readable image")
    if picture.format != "PNG" or picture.size != (32, 32):
        raise HTTPException(status_code=400, detail="expected a 32x32 PNG")

    x = preprocess(np.asarray(picture.convert("RGB"), dtype=np.uint8))
    start = time.perf_counter()
    class_id, confidence = predict(x)
    latency_ms = (time.perf_counter() - start) * 1000
    if "used_tree" in extra:
        extra["used_tree"].clear()          # only needed by bench.py
    return {"variant": VARIANT, "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": confidence, "latency_ms": latency_ms}
