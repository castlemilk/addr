"""Publish a local viewer of the immutable results with original Vicmap imagery."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import final_eave_bearings as result
from .data_level_contours import dump
from .reserve_eave_bearings import INPUT, OUT, digest, read, seal

TEMPLATE = Path(__file__).with_name("review_eave_bearings.html")


def main():
    stats = read(result.REPORT)
    if stats["items"] != digest(result.ITEMS):
        raise ValueError("Score drift")
    data = read(result.ITEMS)
    anchors = read(OUT / "image-fit.json")
    packet = read(INPUT)
    photos = {}
    for k, w in packet["photos"].items():
        if digest(w["photo"]) != w["sha"]:
            raise ValueError("Different photo")
        with Image.open(w["photo"]) as im:
            size = im.size
        photos[k] = dict(path=os.path.relpath(w["photo"], OUT), size=size)
    items = {}
    shifts = {}
    for k, z in data.items():
        d = z["drawings"]
        geom = {j: v for j, v in d.items() if j != "learned"}
        items[k] = dict(
            group=z["group"],
            title=z["title"],
            source=z["source"],
            stage=z["firstFailure"],
            reason=z["reason"],
            shape=geom,
            truth=z["truth"],
            alt=z.get("alt"),
            ratings={
                j: [s["iou"], s["maxM"], s["falseAdd"], s["falseCut"], s["addedM2"]]
                for j, s in z["values"].items()
                if j != "learned"
            },
            delta=round(anchors[k]["photoDegrees"] - anchors[k]["mapDegrees"], 2)
            if k in anchors
            else None,
        )
        if z.get("alt") and k in anchors:
            g = packet["photos"][z["source"]]["g"]
            dx, dy = anchors[k]["shiftM"][0]
            y = Polygon(*z["alt"])
            vals = {}
            for name in ("before", "diagnostic"):
                p = Polygon(*d[name])
                shifted = translate(p, dx / g, dy / g)
                key = "alignment" if name == "before" else "alignedDraft"
                geom[key] = dump(shifted)
                for tag, q in [(name, p), (key, shifted)]:
                    vals[tag] = [
                        round((q & y).area / (q | y).area, 7),
                        round(q.hausdorff_distance(y) * g, 5),
                    ]
            items[k].update(photo=vals, offset=[dx, dy])
            shifts[k] = dict(group=z["group"], dx=dx, dy=dy, values=vals)
    checks = {}
    for cohort in ("edited", "accepted"):
        subset = [s for s in shifts.values() if s["group"] == cohort]
        raw = np.array([s["values"]["before"] for s in subset])
        shifted = np.array([s["values"]["alignment"] for s in subset])
        checks[cohort] = dict(
            n=len(subset),
            improved=int((raw[:, 0] < shifted[:, 0]).sum()),
            worse=int((raw[:, 0] > shifted[:, 0]).sum()),
            before=raw.mean(0).tolist(),
            after=shifted.mean(0).tolist(),
        )
    seal(
        OUT / "photo.json",
        dict(
            rows=shifts,
            summary=checks,
            source=digest(result.ITEMS),
            imageFit=digest(OUT / "image-fit.json"),
        ),
    )
    value = json.dumps(
        dict(items=items, photos=photos), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("/*DATA*/ null", value)
    if value not in page:
        raise ValueError("No data slot")
    (OUT / "index.html").write_text(page)
    print(len(items), "drawings", len(photos), "photos")


if __name__ == "__main__":
    main()
