import json
from pathlib import Path


def load(name):
    path = Path(__file__).resolve().parent.parent / name
    with path.open() as f:
        return json.load(f)["model"]
