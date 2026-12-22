"""Build the review from the exact scored outlines and original aerial frames."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt
from shapely.geometry import Polygon

from .check_roof_turns import archive, key
from .train_roof_turns import OUT, PRIOR, digest, read


def caption(test, shifted):
    e = test["evidence"]
    before, after = test["before"], test["after"]
    status = "Recovered" if after["hit"] else "Missed"
    if after["hit"] and before["hit"]:
        status = "Retained"
    if shifted:
        note = "The starting edge moves 30 cm at its centre and tilts slightly. The aerial stays fixed."
        if before["iou"] > after["iou"]:
            lost = after["missing"] - before["missing"]
            spared = before["extra"] - after["extra"]
            note += f" The new outline leaves out {lost:.2f} m² more roof while removing {spared:.2f} m² of excess area."
            status = "Lower overlap"
    elif not e:
        why = test.get("diagnosis", {}).get("reason")
        note = {
            "turn evidence": "The model could not verify both corners in the aerial.",
            "adjacent sides": "The proposed step could not connect safely to the two neighbouring walls.",
            "selector": "The candidate failed the final comparison with a straight or tilted eave.",
            "no connected pair": "The model found no connected pair of turns.",
            "unbalanced change": "The areas added and removed were too different for a safe correction.",
            "protected outline": "This outline already has separate roof levels. The model left them intact.",
        }.get(why, "The previous outline stays in place.")
        if not after["hit"]:
            note += " The model still misses the surveyed step."
    elif "transverseM" in e:
        note = f"{e['otherSides']} other edges indicate a {abs(e['transverseM']):.2f} m sideways offset. Moving both turns together brings the outline closer to the survey."
    else:
        note = "The model fits three straight runs and checks both short connecting edges against the aerial."
    if before["share"] != after["share"]:
        note += f" Coverage of the missing area goes from {before['share']:.1%} to {after['share']:.1%}."
    return status, note


def build():
    test = read(OUT / "challenge.json")
    repeat = read(OUT / "sensitivity.json")
    if (
        test["source"] != repeat["source"]
        or test["source"] != digest(OUT / "model.json")
        or test["earlier"] != repeat["baseline"]
        or test["earlier"] != digest(PRIOR / "challenge.json")
        or test["selector"] != repeat["selector"]
        or test["selector"] != digest(OUT / "selector.json")
    ):
        raise ValueError("Changed benchmark or model")
    rows = []
    for (x, parent), c in zip(archive(), test["trials"], strict=True):
        if key(x) != key(c):
            raise ValueError("Changed order")
        if c["kind"] != "stairs":
            continue
        v = c["vertex"]
        path = Path(x["image"]["path"])
        if digest(path) != x["image"]["sha256"]:
            raise ValueError("Changed aerial")
        with Image.open(path) as im:
            size = im.size
        truth = from_wkt(x["reference"])
        pts = np.array(truth.exterior.coords[:-1])
        if not truth.exterior.is_ccw:
            pts = pts[::-1]
        target = np.roll(pts, -v, axis=0)[:6].tolist()
        code = c["id"][3:11] + "-" + str(v)
        variants = [c] + [
            r for r in repeat["trials"] if r["id"] == c["id"] and r["vertex"] == v and r["evidence"]
        ]
        for trial in variants:
            shifted = "direction" in trial
            if shifted:
                start, old, new = trial["outlines"]
                uid = code + ("-in" if trial["direction"] > 0 else "-out")
            else:
                start = list(from_wkt(x["start"]).exterior.coords)
                old = parent["outline"] or list(from_wkt(x["old"]).exterior.coords)
                new = c["outline"] or old
                uid = code
            state, note = caption(trial, shifted)
            scores = [100 * trial[k]["iou"] for k in ("before", "after")]
            for points, expected in zip((old, new), scores, strict=True):
                p = Polygon(points)
                if abs(100 * p.intersection(truth).area / p.union(truth).area - expected) > 0.01:
                    raise ValueError("Mismatched drawing " + uid)
            rows.append(
                dict(
                    id=uid,
                    diagnostic=trial.get("diagnosis"),
                    title="Shifted starting edge" if shifted else "Stepped eaves",
                    status=state + " · " + ("alignment test" if shifted else "simulated cut"),
                    note=note,
                    photo=os.path.relpath(path, OUT),
                    size=size,
                    before=old,
                    after=new,
                    ref=list(truth.exterior.coords),
                    scores=scores,
                    target=target,
                    start=start,
                    changed=trial["evidence"] is not None,
                    shifted=shifted,
                    hit=trial["after"]["hit"],
                )
            )
    rows.sort(key=lambda r: (r["shifted"], not r["changed"], r["hit"], r["id"]))
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate case")
    (OUT / "review.js").write_text(
        "const ROOFS = " + json.dumps(rows, separators=(",", ":")) + ";\n"
    )
    print("Generated", len(rows), "photos and comparisons")


if __name__ == "__main__":
    build()
