"""Replay the boundary detector on every new photo before reading any reference faces."""

import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_shadow_eaves as model

ROOT = Path(".run/shadow-backtest")
OUT = Path("docs/mooroolbark-residential/shadow-backtest")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    )
    tmp.replace(path)


def image(row):
    p = Path(row["image"]["path"])
    if digest(p) != row["image"]["sha256"]:
        raise ValueError("Image mismatch " + row["id"])
    with Image.open(p) as im:
        return im.convert("RGB")


def propose(row):
    shell = row["eave"]
    shape = Polygon(shell["ring"], shell["holes"])
    g = row["metresPerPixel"]
    rgb = image(row)
    fit = model.detect(rgb, shape, g)
    if fit is None:
        return None
    return dict(
        ring=(fit["ring"] / g).tolist(), ridge=(fit["ridge"] / g).tolist(), dark=fit["dark"]
    )


def predict():
    path = ROOT / "roster.json"
    script = Path(model.__file__)
    signature = dict(model=digest(script), roster=digest(path))
    rows = read(path)
    cv2.setNumThreads(1)
    predictions = {r["id"]: propose(r) for r in rows}
    if len(predictions) != len(rows) or signature != dict(
        model=digest(script), roster=digest(path)
    ):
        raise ValueError("Duplicate case, changed roster or changed detector")
    write(ROOT / "predictions.json", dict(**signature, roofs=predictions))
    print(
        len(rows),
        "images,",
        sum(bool(p) for p in predictions.values()),
        "proposed cuts",
        flush=True,
    )
    return predictions


if __name__ == "__main__":
    predict()
