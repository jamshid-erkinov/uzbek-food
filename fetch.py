"""Downloads the model (16 MB) from Hugging Face into model/download. Run it once:   python fetch.py"""
import hashlib
import time
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/Jamshidbek0722/uzbek-food/resolve/5752ec968b9769e6ea02c87c8a1618301f022fbb/"   # one fixed version
FILES = {   # name: SHA-256
    "model.onnx": "a17185d966bef39a2dc64f682c42d595d3482dedb58b07eb4e976855474fa10c",
}
FOLDER = Path(__file__).resolve().parent / "model" / "download"


def right(path, sha):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def fetch(name, sha):
    path = FOLDER / Path(name).name
    FOLDER.mkdir(parents=True, exist_ok=True)
    for pause in (0, 10, 30, 60, 120, 120):   # Hugging Face sometimes asks to wait
        if right(path, sha):
            return
        time.sleep(pause)
        try:
            urllib.request.urlretrieve(URL + name, path)
        except OSError as error:
            print(name, error)
    if not right(path, sha):
        raise SystemExit(f"{name} did not download, try again later")


if __name__ == "__main__":
    for name, sha in FILES.items():
        fetch(name, sha)
        print(FOLDER / Path(name).name)
