"""Predict the projected envelope and its distinct surfaces, then open the local edits."""

import argparse
import json
import os
from collections import Counter

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import snap, unary_union

from ..roof_footprint_parts import route
from .mooroolbark_vicmap_corpus import Archive
from .predict_shadow_eaves import read
from .replay_level_support import DRAWINGS, LOCAL, PRIOR, polygon
from .replay_wing_continuity import aggregate, measure
from .train_footprint_parts import (
    GROUPS,
    LEVELS,
    OUT,
    PREV,
    WORK,
    digest,
    image,
    infer,
    write,
)


def weights():
    info = read(OUT / "model.json")
    heads = []
    for key in ["footprint", "separate", "attachment"]:
        f = OUT / (key + ".npz")
        if digest(f) != info["heads"][key]:
            raise ValueError("Wrong weights")
        heads.append(dict(np.load(f)))
    return info, heads


def splits():
    ids = set()
    for group in GROUPS:
        path = LEVELS / (group + "-ids.json")
        rows = read(path)
        if ids.intersection(rows) or len(rows) != len(set(rows)):
            raise ValueError("Shared roof")
        ids.update(rows)
    return ids


def wide(row, archive):
    raw = np.asarray(image(row))
    h, w = raw.shape[:2]
    for pad in (120, 64, 0):
        frame = dict(
            id=row["id"], bounds=(np.array(row["bounds"]) + [-pad, -pad, pad, pad]).tolist()
        )
        if not archive.chip(frame, workspace=WORK):
            continue
        path = WORK / "chips" / (row["id"] + ".png")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        if not np.array_equal(rgb[pad : pad + h, pad : pad + w], raw):
            raise ValueError("Shifted frame")
        frame.update(
            size=[w + pad * 2, h + pad * 2], offset=[pad, pad], src=os.path.relpath(path, OUT)
        )
        return frame, rgb
    raise ValueError("Missing source imagery")


def freeze():
    cv2.setNumThreads(1)
    ids = splits()
    model, heads = weights()
    old = read(PREV / "predictions.json")
    baseline = digest(PREV / "predictions.json")
    if (
        old["baseline"] != digest(LEVELS / "predictions.json")
        or baseline != read(PREV / "results.json")["predictions"]
        or model["trainingIds"] != digest(LEVELS / "train-ids.json")
        or model["calibrationIds"] != digest(LEVELS / "calibration-ids.json")
    ):
        raise ValueError("Stale predictions")
    drawings = read(DRAWINGS)
    saved = WORK / "context.json"
    cache = read(saved) if saved.exists() else {}
    archive = None
    rows = {}
    for row in read(LOCAL / "local-inputs.json"):
        k = row["id"]
        if k in ids or k in rows:
            raise ValueError("Changed split")
        prev = old["rows"][k]
        p = Polygon(prev["ring"], drawings[k]["after"].get("holes", []))
        if (
            k in cache
            and cache[k]["photo"] == row["image"]["sha256"]
            and (OUT / cache[k]["frame"]["src"]).exists()
        ):
            frame = cache[k]["frame"]
            path = OUT / frame["src"]
            if digest(path) != frame["chipSha256"]:
                raise ValueError("Changed context")
            rgb = cv2.imread(str(path))[:, :, ::-1].copy()
            x, y = frame["offset"]
            orig = np.asarray(image(row))
            h, w = orig.shape[:2]
            if not np.array_equal(orig, rgb[y : y + h, x : x + w]):
                raise ValueError("Drift")
        else:
            if archive is None:
                archive = Archive()
            frame, rgb = wide(row, archive)
            cache[k] = dict(photo=row["image"]["sha256"], frame=frame)
        z = route(
            p,
            prev["panels"],
            rgb,
            np.array(frame["offset"]),
            row["metresPerPixel"],
            model,
            heads,
            infer,
        )
        z.update(
            frame=frame,
            g=row["metresPerPixel"],
            photo=row["image"]["sha256"],
            holes=[list(h.coords) for h in p.interiors],
        )
        if len(z["parts"]) < sum(bool(o["display"]) for o in prev["panels"]):
            raise ValueError("Lost a previously visible surface")
        plan = footprint(Polygon(z["main"], z["holes"]), z["parts"])
        z["footprint"] = dict(ring=exterior(plan), holes=[list(h.coords) for h in plan.interiors])
        rows[k] = z
    if len(rows) != 190 or old["rows"].keys() != rows.keys():
        raise ValueError("Wrong cohort")
    write(saved, cache)
    write(
        OUT / "predictions.json",
        dict(
            rows=rows,
            baseline=baseline,
            inputs=digest(LOCAL / "local-inputs.json"),
            model=digest(OUT / "model.json"),
        ),
    )
    print(
        Counter(z["decision"] for z in rows.values()),
        Counter(z["frame"]["offset"][0] for z in rows.values()),
    )


def footprint(main, parts):
    polys = [main, *[snap(Polygon(part), main, 1.0e-7) for part in parts]]
    if any(not p.is_valid or p.is_empty for p in polys):
        raise ValueError("Invalid component")
    out = unary_union(polys)
    if not out.is_valid or sum(p.area for p in polys) - out.area > 1.0e-6:
        raise ValueError("Overlapping surfaces")
    return out


def exterior(p):
    if p.geom_type != "Polygon":
        raise ValueError("Disconnected overlay")
    return list(p.exterior.coords)


def score():
    labels = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    lock = read(OUT / "predictions.json")
    old = read(PREV / "predictions.json")["rows"]
    prior = read(PREV / "results.json")
    if (
        lock["baseline"] != digest(PREV / "predictions.json")
        or lock["model"] != digest(OUT / "model.json")
        or lock["inputs"] != digest(LOCAL / "local-inputs.json")
        or prior["references"] != digest(LOCAL / "local-labels.json")
        or prior["queue"] != digest(PRIOR / "skipped.json")
    ):
        raise ValueError("Inputs changed")
    targets = {t["code"]: t for t in read(PRIOR / "skipped.json")}
    rows = []
    for v in read(PREV / "cases.json"):
        k = v["id"]
        truth = polygon(labels[k])
        r = lock["rows"][k]
        g = r["g"]
        if (
            not truth.equals(Polygon(v["ref"], v["refHoles"]))
            or r["photo"] != labels[k]["photo"]
            or labels[k]["group"] != v["group"]
            or v["after"] != old[k]["ring"]
            or digest(OUT / r["frame"]["src"]) != r["frame"]["chipSha256"]
        ):
            raise ValueError("Wrong edit or photo")
        if v["target"] and not Polygon(v["target"]).equals(Polygon(targets[v["code"]]["points"])):
            raise ValueError("Wrong target")
        prev = Polygon(old[k]["ring"], v["holes"])
        before_parts = [c["points"] for c in old[k]["panels"] if c["display"]]
        base = footprint(prev, before_parts)
        main = Polygon(r["main"], r["holes"])
        after = polygon(r["footprint"])
        if not after.equals(footprint(main, r["parts"])):
            raise ValueError("Lost a surface")
        metrics = {
            name: measure(v, p, truth, g, None)
            for name, p in [("legacy", prev), ("prior", base), ("main", main), ("new", after)]
        }
        for field in ("iou", "falseAddition", "recovered"):
            if abs(metrics["legacy"][field] - v["metrics"]["new"][field]) > 1.0e-7:
                raise ValueError("Baseline drift")
        diff = after.difference(base)
        delta = dict(
            inside=diff.intersection(truth).area * g * g,
            outside=diff.difference(truth).area * g * g,
            lost=base.difference(after).intersection(truth).area * g * g,
        )
        item = {
            key: v[key]
            for key in (
                "id",
                "group",
                "code",
                "title",
                "kind",
                "target",
                "holes",
                "ref",
                "refHoles",
                "original",
            )
        }
        item.update({x: r["frame"][x] for x in ["size", "offset", "src"]})
        item.update(
            before=exterior(prev),
            oldParts=before_parts,
            oldFull=exterior(base),
            main=r["main"],
            parts=r["parts"],
            after=exterior(after),
            decision=r["decision"],
            options=r["options"],
            metrics=metrics,
            delta=delta,
        )
        rows.append(item)
        if r["options"] or (v["kind"] == "wing" and not metrics["legacy"]["recovered"]):
            print(
                v["code"],
                r["decision"],
                [round(metrics[m]["iou"] * 100, 2) for m in metrics],
                round(metrics["new"]["share"], 4),
                delta,
            )
    stats = {}
    for group, n in (("edited", 56), ("accepted", 134)):
        pool = [v for v in rows if v["group"] == group]
        if len(pool) != n or len({v["id"] for v in pool}) != n:
            raise ValueError("Wrong cohort size")
        stats[group] = {k: aggregate(pool, k) for k in ("legacy", "prior", "main", "new")}
        print(group, stats[group]["new"])
    write(OUT / "cases.json", rows)
    result = dict(
        stats=stats,
        predictions=digest(OUT / "predictions.json"),
        references=prior["references"],
        queue=prior["queue"],
        cases=digest(OUT / "cases.json"),
    )
    write(OUT / "results.json", result)
    (OUT / "data.js").write_text(
        "const benchmark="
        + json.dumps(dict(rows=rows, stats=stats), separators=(",", ":"), allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "score"])
    if ap.parse_args().stage == "predict":
        freeze()
    else:
        score()
