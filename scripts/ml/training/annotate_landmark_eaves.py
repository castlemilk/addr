"""Bind reviewed eaves to native pixel frames. No provisional ring becomes a polygon target."""

from collections import Counter

import numpy as np
from PIL import Image
from shapely import Polygon, box
from shapely.affinity import translate
from shapely.geometry import shape

from . import train_eave_pairs as prior
from .capture_landmark_eaves import OUT, WORK, digest, read, verify
from .train_eave_observer import seal, sources

MARKS = OUT / "annotations.json"


def main():
    verify()
    catalog = sources() | read(WORK / "catalog.json")
    old = read(OUT.parent / "local-returns/annotations.json")["rows"]
    used = []
    for k, r in old.items():
        if r["role"] == "train" and r["eligible"]:
            v = catalog[r["source"]]
            used.append((k, "vic", translate(shape(r["full"]), *v["bounds"][:2])))
    prior_accepted = set(read(prior.FIT)["trainPhotos"])
    prior_cal = set(read(prior.FIT)["calPhotos"])
    if prior_cal & prior_accepted:
        raise ValueError("Training and calibration overlap")
    marks = read(WORK / "traces.json")
    rows = []
    for r in read(OUT / "sources.json"):
        if r["role"] != "train":
            continue
        k = r["id"]
        z = marks.pop(k)
        src = catalog[r["key"]]
        if (
            src["role"] != "train"
            or r["sha"] != digest(src["photo"])
            or src["sha"] != r["sha"]
            or src["sha"] in prior_cal
        ):
            raise ValueError(k)
        x, y, size = r["crop"]
        xy = np.array(z["p"]).reshape(-1, 2) + [x, y]
        if len(xy):
            p = Polygon(xy)
            with Image.open(src["photo"]) as photo:
                if not p.is_valid or not p.exterior.is_ccw or not box(0, 0, *photo.size).covers(p):
                    raise ValueError(k)
            if "bounds" in src:
                view = "vic"
                q = translate(p, *src["bounds"][:2])
            else:
                view = r["key"]
                q = p
            for name, group, prev in used:
                if view == group and prev.intersection(q).area > 0.04 * min(prev.area, q.area):
                    raise ValueError((k, name))
            used.append((k, view, q))
        if set(z["use"]) & set(z["exclude"]) or set(z["use"] + z["exclude"]) != set(range(len(xy))):
            raise ValueError("Missing review")
        edges = []
        for i, a in enumerate(xy):
            b = xy[(i + 1) % len(xy)]
            span = np.linalg.norm(b - a) * r["g"]
            trusted = i in z["use"] and span >= 1.0
            edges.append(
                dict(
                    edge=i,
                    metres=float(span),
                    trust=bool(trusted),
                    reason="use" if trusted else "short" if i in z["use"] else "uncertain",
                )
            )
        rows.append(
            {
                **r,
                **z,
                "points": xy.tolist(),
                "edges": edges,
                "used": [s["edge"] for s in edges if s["trust"]],
            }
        )
    if marks:
        raise ValueError("Orphan")
    counts = Counter()
    for r in rows:
        tag = "Vicmap" if r["id"].startswith("V") else "ACT"
        counts[tag + "Inspected"] += 1
        counts[tag + "Used"] += bool(r["used"])
        counts[tag + "Eaves"] += len(r["used"])
    seal(
        MARKS,
        dict(
            rows=rows,
            counts=counts,
            reviewer="assistant visual review",
            authority="AI edge-only training, no human decision",
            revision=2,
            drafts=digest(OUT / "drafts.json"),
            sources=digest(OUT / "sources.json"),
            eligibility="Selected edges >= 1 m on disjoint development sites only. All whole polygons provisional.",
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()
