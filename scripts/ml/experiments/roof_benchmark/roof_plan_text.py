"""Read a plan or exterior photo on its native grid and retain source-bound text for roof review."""

from __future__ import annotations

import argparse
import math
import re
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...scene_experiment import digest

COMPONENTS = re.compile(
    r"\b(garage|carport|verandah?|porch|deck|pergola|balcony|gazebo|shed|residence)\b", re.I
)
FOLDS = re.compile(r"\b(hip(?:ped)?|gable(?:d)?|ridge|valley|pitch)\b", re.I)
DIMENSIONS = re.compile(r"(?<![\d.])(\d{1,2}\.\d{1,2})\s*[x×]\s*(\d{1,2}\.\d{1,2})(?![\d.])", re.I)
KINDS = ("floor_plan", "roof_plan", "elevation", "street_photo")
VERSION = "roof-document-ocr-v1"


def words(text):
    value = re.sub(r"\brd\b", "road", text.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", value))


def _views(image):
    """Keep the whole-page reading, then read overlapping detail windows in the same frame."""
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(1.0, 2200 / max(w, h))
    if scale < 1:
        rgb = cv2.resize(
            rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
    h1, w1 = rgb.shape[:2]
    yield "whole", rgb, (0, 0), (w / w1, h / h1)
    size = 720
    for y in np.linspace(0, max(0, h1 - size), max(1, math.ceil((h1 - size) / 550) + 1), dtype=int):
        for x in np.linspace(
            0, max(0, w1 - size), max(1, math.ceil((w1 - size) / 550) + 1), dtype=int
        ):
            tile = rgb[y : y + size, x : x + size]
            # A local reading enlarges the print without creating additional source observations.
            upscale = 1.35
            ht, wt = tile.shape[:2]
            tile = cv2.resize(
                tile,
                (max(1, round(wt * upscale)), max(1, round(ht * upscale))),
                interpolation=cv2.INTER_CUBIC,
            )
            yield (
                "detail",
                tile,
                (x * w / w1, y * h / h1),
                (
                    w / w1 * wt / tile.shape[1],
                    h / h1 * ht / tile.shape[0],
                ),
            )


def _duplicate(a, b):
    if words(a["text"]) != words(b["text"]):
        return False
    x, y, X, Y = a["box"]
    u, v, U, V = b["box"]
    common = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return common >= 0.55 * min((X - x) * (Y - y), (U - u) * (V - v))


def _dimensions(label, detections):
    x, y, X, Y = label["box"]
    height = Y - y
    possible = []
    for row in detections:
        matched = DIMENSIONS.search(row["text"])
        if not matched:
            continue
        u, v, U, V = row["box"]
        if (
            abs((u + U) / 2 - (x + X) / 2) > max(1.3 * height, (X - x) * 0.65)
            or not -height <= v - Y <= height * 1.5
        ):
            continue
        possible.append((abs(v - Y), [float(n) for n in matched.groups()], row["box"]))
    if len({tuple(dims) for _, dims, _ in possible}) != 1:
        return None
    _, dimensions, box = min(possible)
    return {"printedPair": dimensions, "box": box}


def summarize(rows, kind, address):
    key = words(address)
    matched = bool(key) and any(f" {key} " in f" {words(row['text'])} " for row in rows)
    labels = []
    if kind != "street_photo":
        for row in rows:
            for tag in COMPONENTS.findall(row["text"]):
                tag = tag.casefold()
                tag = "verandah" if tag == "veranda" else tag
                labels.append(
                    {
                        "component": tag,
                        "box": row["box"],
                        "text": row["text"],
                        "printedDimensions": _dimensions(row, rows),
                    }
                )
    structural = [
        {"text": row["text"], "box": row["box"]}
        for row in rows
        if kind in ("roof_plan", "elevation") and FOLDS.search(row["text"])
    ]
    number = re.match(r"^\d+[a-z]?\b", key)
    return {
        "addressRead": matched,
        "streetNumberRead": bool(
            kind == "street_photo"
            and number
            and any(words(row["text"]) == number[0] for row in rows)
        ),
        "components": labels,
        "roofCallouts": structural,
    }


def extract(path, kind, address, *, engine=None):
    if kind not in KINDS:
        raise ValueError("Unsupported source type")
    if engine is None:
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    image_hash = digest(path)
    with Image.open(path) as photo:
        width, height = photo.size
        rows = []
        for mode, view, offset, factor in _views(photo):
            detected, _ = engine(cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            for quad, value, score in detected or []:
                if float(score) < 0.78 or not words(value):
                    continue
                pts = np.asarray(quad) * factor + offset
                bounds = np.clip(
                    [*pts.min(axis=0), *pts.max(axis=0)], 0, [width, height, width, height]
                )
                x, y, X, Y = bounds.round(1).tolist()
                if x >= X or y >= Y:
                    continue
                row = {
                    "text": value.strip(),
                    "score": round(float(score), 4),
                    "box": [x, y, X, Y],
                    "passes": [mode],
                }
                old = next((r for r in rows if _duplicate(r, row)), None)
                if old is None:
                    rows.append(row)
                elif mode not in old["passes"]:
                    old["passes"].append(mode)
    return {
        "version": VERSION,
        "engine": "RapidOCR " + version("rapidocr-onnxruntime"),
        "sourceSha256": image_hash,
        "size": [width, height],
        "kind": kind,
        "address": address,
        "wholeOnly": summarize([r for r in rows if "whole" in r["passes"]], kind, address),
        "combined": summarize(rows, kind, address),
        "readings": rows,
    }


if __name__ == "__main__":
    from .pilot_line_replay import freeze

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.out, extract(args.image, args.kind, args.address)))
