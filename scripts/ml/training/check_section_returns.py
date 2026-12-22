"""Verify exposed corners on the original registered photographs."""

from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from .. import roof_section_returns as turns
from ..roof_level_support import segments
from .predict_shadow_eaves import image, read
from .train_attached_sections import GROUPS, WORK, digest, roster, write


def verify(rgb, p, g, rings):
    lines = segments(rgb, g)
    seen = []
    for ring in rings:
        offsets = turns.returns(lines, ring, g)
        candidate = turns.footprint(p, ring, offsets, g)
        seen.append(
            dict(
                returns=offsets,
                outline=(list(candidate.exterior.coords) if candidate is not None else None),
            )
        )
    return seen


def collect():
    cv2.setNumThreads(1)
    for key in GROUPS[1:]:
        photos = {r["input"]["id"]: r["input"] for _, r in roster(key)}
        results = []
        for r in read(WORK / (key + ".json"))["items"]:
            if r["count"]:
                rgb = np.asarray(image(photos[r["uid"]]))
                results.extend(verify(rgb, from_wkt(r["start"]), r["g"], r["candidates"]))
        write(
            WORK / (key + "-corners.json"),
            dict(
                source=digest(Path(turns.__file__)),
                cases=digest(WORK / (key + ".json")),
                code=digest(Path(__file__)),
                results=results,
            ),
        )
        print(key, len(results), sum(bool(r["outline"]) for r in results))


def load(key):
    info = read(WORK / (key + "-corners.json"))
    if (
        info["source"] != digest(Path(turns.__file__))
        or info["code"] != digest(Path(__file__))
        or info["cases"] != digest(WORK / (key + ".json"))
    ):
        raise ValueError("Different return search")
    return info["results"]


if __name__ == "__main__":
    collect()
