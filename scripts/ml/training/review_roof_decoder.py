"""Review every original in the unshifted Vicmap chip. Read proposals only after prediction lock."""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import Polygon

from .fieldwork_roof_decoder import QUALITY, TITLES, fw, graphs, native
from .holds_roof_decoder import HOLD
from .infer_roof_decoder import LOCK, OUT, PRED, WORK, digest, files, read
from .inventory_roof_decoder import INDEX, PARENTS
from .judge_corner_anchors import DETAIL
from .judge_whole_eaves import measure
from .run_corner_anchors import io

ROOT = fw.DEFAULT_REMOTE_URL + "/?project=" + fw.DEFAULT_PROJECT + "&item="
DISPLAY = ["saved", "before", "pixels", "pyramid", "pyramid_auto"]
DIRECT = OUT / "traces.json"


def compare(shapes, trace, g):
    p = io.poly(shapes["before"])
    return {k: measure(p, io.poly(shapes[k]), trace, g) for k in DISPLAY}


def receipt(row, trace):
    number = row["id"]
    upload = read(OUT / "fieldwork" / f"{number}.json")
    coords = native(row, trace)
    features = graphs.annotations(
        dict(
            eave=dict(
                ring=coords, confidence="visible" if trace["confidence"] == "H" else "uncertain"
            )
        ),
        row["w"],
        row["h"],
        fw.DEFAULT_PROJECT,
    )
    if (
        upload["drawing"] != fw.sha256(fw.canonical(features))
        or QUALITY[trace["confidence"]] != upload["confidence"]
    ):
        raise ValueError(("Unmatched proposal", number))
    return upload, coords


def cases():
    lock = read(LOCK)
    if lock["outputs"] != digest(PRED) or lock["files"] != files():
        raise ValueError("Unverified predictions")
    predictions = {r["code"]: r for r in read(PRED) if r["kind"] == "local"}
    old = {r["code"]: r for h in ("edited", "accepted") for r in read(DETAIL)[h]}
    traces = read(WORK / "direct.json")
    held = read(HOLD)
    photos = read(INDEX)
    if set(traces) & set(held) or set(traces) | set(held) != {str(r["id"]) for r in photos}:
        raise ValueError("Expected exactly one review per source")
    records = []
    for r in photos:
        k, n = r["code"], str(r["id"])
        item = read(PARENTS / f"{n}.json")
        p = predictions.pop(k)
        if digest(r["path"]) != p["source"] or p["source"] != r["sha"] or p["g"] != r["g"]:
            raise ValueError(("Changed photo", k))
        saved = old.pop(k)
        shapes = dict(
            saved=saved["truth"], **{key: p["drawings"][key] for key in DISPLAY if key != "saved"}
        )
        if n in traces:
            annotation = traces[n]
            verified, line = receipt(r, annotation)
            marks = compare(shapes, Polygon(line), r["g"])
            shapes["direct"] = [line, []]
            detail = dict(
                values=marks,
                confidence=verified["confidence"],
                note=annotation["note"],
                link=verified["url"],
            )
        else:
            verified = held[n]
            detail = dict(values=None, confidence="held", note=verified["reason"], link=ROOT + k)
        if (
            verified["parent"] != k
            or verified["photo"] != r["sha"]
            or verified["trainingEligible"]
            or not verified["humanStateUnchanged"]
        ):
            raise ValueError(("Unbound review", k))
        name = TITLES.get(r["id"], "")
        if not name:
            parts = item["title"].split(" · ")
            name = next(
                (
                    a.strip()
                    for a in parts[1:]
                    if any(
                        a.rstrip().endswith(x)
                        for x in (
                            "Drive",
                            "Road",
                            "Avenue",
                            "Crescent",
                            "Street",
                            "Grove",
                            "Court",
                            "Rise",
                            "Close",
                        )
                    )
                ),
                "",
            )
        records.append(
            dict(
                number=r["id"],
                title=name or r["scene"],
                source=ROOT + k,
                group=r["group"],
                sha=r["sha"],
                photo=os.path.relpath(r["path"], OUT),
                w=r["w"],
                h=r["h"],
                scale=r["g"],
                center=io.poly(shapes["before"]).centroid.coords[0],
                referenceCheck=saved["values"]["before"]["iou"],
                drawings=shapes,
                **detail,
            )
        )
    if predictions or old or len(records) != 190:
        raise ValueError("Incomplete score")
    return records


def summarize(rows):
    result = {}
    for group in ("edited", "accepted"):
        cohort = [r for r in rows if r["group"] == group]
        judged = [r for r in cohort if r["values"]]
        stats = {}
        for name in DISPLAY:
            metrics = [r["values"][name] for r in judged]
            stats[name] = dict(
                iou=round(float(np.mean([q["iou"] for q in metrics])), 6),
                under90=sum(q["iou"] < 0.9 for q in metrics),
                misses=sum(q["maxM"] > 0.35 for q in metrics),
                falseAdd=sum(q["falseAdd"] for q in metrics),
                falseCut=sum(q["falseCut"] for q in metrics),
                wins=sum(
                    q["iou"] > r["values"]["before"]["iou"]
                    for q, r in zip(metrics, judged, strict=True)
                ),
                losses=sum(
                    q["iou"] < r["values"]["before"]["iou"]
                    for q, r in zip(metrics, judged, strict=True)
                ),
            )
        result[group] = dict(
            counts=dict(Counter(r["confidence"] for r in cohort)), n=len(judged), metrics=stats
        )
    return result


def with_sides(rows):
    """Join the second sealed prediction after scoring. Keep the initial evidence immutable."""
    from . import project_roof_decoder as side

    lock = read(side.LOCK)
    if lock["files"] != side.hashes() or digest(side.PRED) != lock["outputs"]:
        raise ValueError("Changed side model")
    local = {r["code"]: r for r in read(side.PRED) if r["kind"] == "local"}
    keys = {r["id"]: r["code"] for r in read(INDEX)}
    for r in rows:
        z = local.pop(keys[r["number"]])
        if z["source"] != r["sha"] or r["drawings"]["before"] != z["drawings"]["before"]:
            raise ValueError("Wrong overlay frame")
        for k in ("features", "rgb"):
            r["drawings"][k] = z["drawings"][k]
            if r["values"] is not None:
                p, q, y = [io.poly(r["drawings"][t]) for t in ("before", k, "direct")]
                r["values"][k] = measure(p, q, y, r["scale"])
    if local:
        raise ValueError("Incomplete overlays")
    return json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def render():
    data = cases()
    audit = summarize(data)
    root = Path(__file__).with_suffix(".html")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    for p, text in [
        (DIRECT, raw),
        (OUT / "against-traces.json", json.dumps(audit, indent=2, sort_keys=True)),
        (
            OUT / "index.html",
            root.read_text()
            .replace("__BLIND__", json.dumps(read(OUT / "blind.json")).replace("<", "\\u003c"))
            .replace("__CASES__", with_sides(data)),
        ),
    ]:
        if p.exists() and p.read_text() != text:
            raise ValueError(("Changed output", p))
        if not p.exists():
            p.write_text(text)
    print(json.dumps(audit))


if __name__ == "__main__":
    render()
