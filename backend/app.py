"""Which Central Asian dish is this? API and page.   uvicorn backend.app:app"""
import asyncio
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MEMORY_MB = 140   # measured, with the model in memory and a large photo
MAX_BYTES, MAX_PIXELS = 8_000_000, 16_000_000   # the page itself sends at most 1024 x 1024
app = FastAPI(title="Dish by photo")
one_at_a_time = asyncio.Lock()


async def work(function, *args):
    """The model runs in a thread, one visitor at a time. The website puts its own version here, shared by all its apps."""
    async with one_at_a_time:
        return await run_in_threadpool(function, *args)


@lru_cache(maxsize=1)
def report_data():
    report = json.loads((ROOT / "model" / "report.json").read_text())
    return report | {"examples": json.loads((ROOT / "model" / "examples.json").read_text())}


@lru_cache(maxsize=1)
def model():
    import onnxruntime as ort
    path = ROOT / "model" / "download" / "model.onnx"
    if not path.exists():
        raise HTTPException(503, "The model is not here yet: python fetch.py")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.enable_cpu_mem_arena = False   # give memory back after every photo
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def open_photo(data):
    """Bytes -> picture, the right way up, on white if it was transparent"""
    try:
        image = Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP", "GIF", "BMP"])
        image.draft("RGB", (1024, 1024))   # a large JPEG is read in a smaller size, this saves memory
        if image.width * image.height > MAX_PIXELS:
            raise ValueError
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return image if image.mode == "RGB" else image.convert("RGB")
    except Exception:   # Pillow raises many kinds of errors for a broken file
        raise HTTPException(422, "no_photo")


def prepare(image):
    """The same steps as in training: at most 512 px, the short side 256, the middle 224 x 224, ImageNet colours"""
    size = report_data()["input"]
    image.thumbnail((512, 512))
    short = min(image.size)
    image = image.resize([max(int(size["resize"] * side / short), size["resize"]) for side in image.size], Image.Resampling.BILINEAR)
    left, top = (round((side - size["crop"]) / 2) for side in image.size)
    image = image.crop((left, top, left + size["crop"], top + size["crop"]))
    x = (np.asarray(image, np.float32) / 255 - np.float32(size["mean"])) / np.float32(size["std"])
    return x.transpose(2, 0, 1)[None]


def look(data):
    """Chance of every class for one photo"""
    logits = model().run(None, {"image": prepare(open_photo(data))})[0][0]
    chance = np.exp(logits - logits.max())
    return chance / chance.sum()


def answer(data):
    chance, labels = look(data), report_data()["labels"]
    return {"classes": [{"name": labels[i], "score": float(chance[i])} for i in np.argsort(-chance)[:3]]}


async def upload(request):
    """The photo stays in memory only. Reading stops as soon as it is too large."""
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "big")
    return bytes(data)


@app.get("/api/report")
async def report():
    return report_data()


@app.get("/api/ready")
async def ready():
    return {"ready": model.cache_info().currsize > 0}


@app.post("/api/predict")
async def predict(request: Request):
    return await work(answer, await upload(request))


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
