"""Pair first proposals with later, independent Fieldwork decisions on Vicmap.

Only the initial pre-review geometry sets the crop. No local case is used in fitting.
"""

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely import union_all
from shapely.geometry import Point, Polygon, shape

from . import mooroolbark_vicmap_corpus as vic
from .eave_choice_samples import OUT, WORK
from .predict_shadow_eaves import digest, read, write

HISTORY = vic.WORK / "mooroolbark-review-history.json"
BOUNDARY = Path("data/suburbs/mooroolbark/boundary.geojson")
SWEETLAND = "roof-eave-9b97755d714378d1730be22b"


def pair(v, original, edited):
    initial, last = v[0], v[-1]
    m = initial["metadata"]["addr"]
    frame = m["base"]
    scene = vic.frame(m["sceneId"], frame["modelSignature"], frame["imageSha256"])
    if any(last["metadata"]["addr"][k] != m[k] for k in ("crop", "sceneId", "base")):
        raise ValueError("Frame changed")
    old = vic.norm_geometry(original, m)
    # The displayed normalized polygon is authoritative. Legacy
    # overrides.ring may contain crop pixels, not scene pixels.
    updated = vic.norm_geometry(edited, m)
    info = edited.get("properties", {}).get("addr", {})
    overrides = info.get("overrides", {})
    row = vic.make_row(initial["id"], "comparison", m["sceneId"], frame["imageSha256"], scene, old)
    centre = vic.world_shape(row).centroid
    n = 256 * 2**20
    point = Point(
        centre.x / n * 360 - 180,
        math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * centre.y / n)))),
    )
    new = [
        (vic.world(ring, scene) - np.asarray(row["bounds"][:2])).round(5).tolist()
        for ring in updated
    ]
    record = dict(
        id=row["id"],
        annotation=edited["id"],
        family=m["family"],
        revision=last["revision"],
        firstRevision=initial["revision"],
        status=overrides.get("status", last["status"]),
        ring=new[0],
        holes=new[1:],
    )
    return row, point, record


def collect():
    changes = read(HISTORY)
    histories = defaultdict(list)
    for ch in changes["changes"]:
        if ch["kind"] != "item":
            continue
        if ch["operation"] == "delete":
            histories.pop(ch["id"], None)
        else:
            histories[ch["id"]].append(ch["document"])
    controls = {
        r["id"]
        for r in vic.records(vic.REPORT / "corpus.jsonl")
        if r["scope"] == "human-eave" and r["split"] != "excluded-overlap"
    }
    for uid, v in histories.items():
        if len(v) < 2:
            continue
        doc = v[-1]
        m = doc.get("metadata", {}).get("addr", {})
        if m.get("objectKind") != "building" and m.get("family") != "join" and uid != SWEETLAND:
            continue
        originals = {a["id"]: a for a in v[0].get("annotations", [])}
        for ann in doc.get("annotations", []):
            a = originals.get(ann["id"])
            if not a or ann.get("geometry", {}).get("type") != "Polygon":
                continue
            prop = ann.get("properties", {}).get("addr", {})
            if uid == SWEETLAND:
                if ann["id"] != "eave-1":
                    continue
            elif prop.get("fieldworkReview", {}).get("origin") != "fieldwork-user-feedback":
                continue
            changed = a["geometry"] != ann["geometry"]
            if not changed and uid not in controls:
                continue
            if not changed and prop.get("overrides", {}).get("status") != "confirmed":
                continue
            row, pt, rec = pair(v, a, ann)
            rec["group"] = "edited" if changed else "accepted"
            yield row, pt, rec


def build():
    suburb = union_all([shape(f["geometry"]) for f in read(BOUNDARY)["features"]])
    items = sorted(
        collect(), key=lambda t: (t[2]["group"] != "edited", t[0]["id"] != SWEETLAND, t[0]["id"])
    )
    archive = vic.Archive()
    areas, inputs, targets, excluded = [], [], [], []
    for r, pt, z in items:
        geom = vic.world_shape(r)
        target = Polygon(z["ring"], z["holes"])
        reason = None
        if not suburb.covers(pt):
            reason = "outside suburb"
        elif not Polygon(r["rings"][0], r["rings"][1:]).is_valid or not target.is_valid:
            reason = "invalid polygon"
        elif any(
            geom.intersects(g) and geom.intersection(g).area / geom.union(g).area > 0.65
            for g in areas
        ):
            reason = "repeated roof"
        elif not archive.chip(r, workspace=WORK / "vicmap"):
            reason = "missing imagery"
        if reason:
            excluded.append([r["id"], z["group"], reason])
            continue
        areas.append(geom)
        photo = WORK / "vicmap" / "chips" / (r["id"] + ".png")
        inputs.append(
            dict(
                id=r["id"],
                image=dict(path=str(photo), sha256=r["chipSha256"]),
                metresPerPixel=r["g"],
                scene=r["scene"],
                sourceFrame=r["frame"],
                bounds=r["bounds"],
                tiles=r["tiles"],
                eave=dict(ring=r["rings"][0], holes=r["rings"][1:]),
            )
        )
        z["photo"] = r["chipSha256"]
        targets.append(z)
    archive.workers.shutdown()
    print("status", Counter((t["group"], t["status"]) for t in targets))
    print("excluded", Counter((g, a) for _, g, a in excluded))
    for kind, rows in (("inputs", inputs), ("labels", targets)):
        write(OUT / ("local-" + kind + ".json"), rows)
    write(
        OUT / "local.json",
        dict(
            history=digest(HISTORY),
            boundary=digest(BOUNDARY),
            inputs=digest(OUT / "local-inputs.json"),
            labels=digest(OUT / "local-labels.json"),
            excluded=excluded,
        ),
    )


if __name__ == "__main__":
    build()
