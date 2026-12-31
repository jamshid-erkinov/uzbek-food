import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.app import app  # noqa: E402

client = TestClient(app)


def send(data, status=200):
    reply = client.post("/api/predict", content=data, headers={"Content-Type": "image/jpeg"})
    assert reply.status_code == status, reply.text
    return reply.json()


def picture(mode="RGB", size=(300, 200), colour=0, kind="PNG", **more):
    out = BytesIO()
    Image.new(mode, size, colour).save(out, kind, **more)
    return out.getvalue()


def test_pages():
    assert client.get("/").status_code == 200
    facts = client.get("/api/report").json()["facts"]
    assert facts["accuracy"] > facts["base_accuracy"]


def test_examples_give_the_saved_answers():
    for x in client.get("/api/report").json()["examples"]:
        first = send((ROOT / "static" / x["file"]).read_bytes())["classes"][0]
        assert first["name"] == x["predicted"] and abs(first["score"] - x["score"]) < 0.2, x


def test_strange_photos():
    for data in (picture(), picture("L"), picture("RGBA"), picture("P"), picture("I;16"), picture(size=(1, 1)), picture(size=(4000, 20)),
                 picture(size=(6000, 5000), kind="JPEG"), picture(kind="WEBP"), picture(kind="GIF")):
        classes = send(data)["classes"]
        assert 0 < classes[0]["score"] <= 1 and np.isfinite(classes[-1]["score"])


def test_a_turned_photo_is_turned_back():
    image = Image.open(ROOT / "static" / client.get("/api/report").json()["examples"][0]["file"])
    exif = Image.Exif()
    exif[0x0112] = 6   # "turn me by 90 degrees", as phones write it
    straight, turned = BytesIO(), BytesIO()
    image.save(straight, "PNG")
    image.rotate(90, expand=True).save(turned, "PNG", exif=exif)
    a, b = send(straight.getvalue())["classes"][0], send(turned.getvalue())["classes"][0]
    assert a["name"] == b["name"] and abs(a["score"] - b["score"]) < 0.01


def test_not_a_photo():
    for data in (b"", picture(size=(5000, 5000)), b"hello", picture()[:60], b"<svg xmlns='http://www.w3.org/2000/svg'/>"):
        assert send(data, 422)["detail"] == "no_photo"
    assert send(b"\0" * 8_100_000, 413)["detail"] == "big"
