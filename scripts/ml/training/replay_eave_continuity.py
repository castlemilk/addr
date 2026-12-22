"""Freeze proposed eaves before scoring against the archived reference geometry."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt
from shapely.geometry import LineString, Polygon

from ..roof_eave_alignment import tilt_options
from ..roof_eave_continuity import assess_breaks
from ..roof_level_support import segments
from . import replay_turn_selection as last
from .check_step_chain import totals
from .train_eave_continuity import (
    OUT,
    PREVIOUS,
    SOURCE,
    digest,
    read,
    split_check,
    weights,
    write,
)


def frozen():
    info = read(OUT / "model.json")
    if (
        info["parent"] != digest(PREVIOUS / "model.json")
        or info["split"] != split_check()
        or info["alignment"]["source"] != digest(SOURCE.with_name("roof_eave_alignment.py"))
    ):
        raise ValueError("Eave source changed")
    return dict(weights(), factor=info["alignment"]["chosen"])


def original(row):
    img = Path(row["image"]["path"])
    if digest(img) != row["image"]["sha256"]:
        raise ValueError("Changed aerial")
    return cv2.imread(str(img))[:, :, ::-1].copy()


def alignment(p, poly, rgb, g, model, evidence):
    ring = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        ring = ring[::-1]
    for f, v, info in tilt_options(ring, poly, segments(rgb, g), g, rgb, evidence):
        if str(f) == model["factor"]:
            return v, dict(route="alignment", **info)


def store_result(result):
    q, ev = result
    return dict(outline=list(q.exterior.coords), evidence=ev)


def challenge(model):
    shots = read(PREVIOUS / "challenge.json")
    if shots["model"] != digest(PREVIOUS / "model.json") or shots["earlier"] != digest(
        last.PREV / "challenge.json"
    ):
        raise ValueError("Wrong baseline")
    changes = {}
    for i, ((x, first, second), old) in enumerate(
        zip(last.targets(), shots["trials"], strict=True)
    ):
        if last.key(x) != last.key(old):
            raise ValueError("Trial order changed")
        if x["protected"] or x["previous"] or first["outline"] or second["outline"]:
            continue
        rgb = original(x)
        p = from_wkt(x["old"])
        if old["outline"]:
            answer = alignment(p, Polygon(old["outline"]), rgb, x["g"], model, old["evidence"])
        else:
            answer = assess_breaks(p, rgb, x["g"], model)
        if answer:
            changes[str(i)] = store_result(answer)
    return changes


def sensitivity(model):
    prev = read(PREVIOUS / "sensitivity.json")
    if prev["model"] != digest(PREVIOUS / "model.json"):
        raise ValueError("Wrong sensitivity replay")
    photos = {(x["id"], x["vertex"]): x for x, *_ in last.targets() if x["kind"] == "stairs"}
    changes = {}
    for i, old in enumerate(prev["trials"]):
        if old["outline"]:
            x = photos[(old["id"], old["vertex"])]
            change = alignment(
                Polygon(old["start"]),
                Polygon(old["outline"]),
                original(x),
                x["g"],
                model,
                old["evidence"],
            )
            if change:
                changes[str(i)] = store_result(change)
    return changes


def local(model):
    contacts = read(last.PREV.parent / "contacts.json")["rows"]
    changes = {}
    n = 0
    for uid, (p, rgb, g) in last.local():
        seams = [LineString(r["shared"]) for r in contacts.get(uid, [])]
        res = assess_breaks(p, rgb, g, model, seams=seams)
        n += 1
        if res:
            changes[uid] = store_result(res)
    print("local checked", n)
    return changes


def controls(model):
    changes = {}
    counts = Counter()
    for k, (p, rgb, g) in last.controls():
        result = assess_breaks(p, rgb, g, model)
        counts[k.split("/")[0]] += 1
        if result:
            changes[k] = store_result(result)
    print("intact", counts)
    return changes


def predict():
    cv2.setNumThreads(1)
    model = frozen()
    cases = {}
    for run in (challenge, sensitivity, local, controls):
        changes = run(model)
        cases[run.__name__] = changes
        print(run.__name__, len(changes), Counter(v["evidence"]["route"] for v in changes.values()))
    files = ["predictions", "controls", "challenge", "sensitivity", "local"]
    write(
        OUT / "selected.json",
        dict(
            model=digest(OUT / "model.json"),
            earlier={key: digest(PREVIOUS / (key + ".json")) for key in files},
            choices=cases,
        ),
    )


def score():
    from .check_turn_jitter import variants

    record = read(OUT / "selected.json")
    model = digest(OUT / "model.json")
    if record["model"] != model or any(
        digest(PREVIOUS / (key + ".json")) != v for key, v in record["earlier"].items()
    ):
        raise ValueError("Inputs changed after prediction")
    saved = record["choices"]
    prev = read(PREVIOUS / "predictions.json")
    changes = prev["changes"].copy()
    source = read(last.base.ASSOCIATION / "predictions.json")["rows"]
    for uid, proposal in saved["local"].items():
        data = source[uid]
        if data["parts"] or uid in changes:
            raise ValueError("Protected part")
        changes[uid] = dict(
            photo=data["source"],
            outline=(np.asarray(proposal["outline"]) - data["origin"]).tolist(),
            evidence=proposal["evidence"],
            review=True,
        )
    write(
        OUT / "predictions.json",
        dict(
            rows=prev["rows"],
            changes=changes,
            base=digest(PREVIOUS / "predictions.json"),
            model=model,
        ),
    )
    last.base.score(OUT, PREVIOUS)
    groups = read(PREVIOUS / "controls.json")["groups"]
    if any(r["changes"] for r in groups.values()):
        raise ValueError("Changed control")
    for uid, proposal in saved["controls"].items():
        group, key = uid.split("/", 1)
        groups[group]["changes"].append(dict(id=key, **proposal))
    write(OUT / "controls.json", dict(model=model, groups=groups))
    rows = []
    for i, ((x, *_), old) in enumerate(
        zip(last.targets(), read(PREVIOUS / "challenge.json")["trials"], strict=True)
    ):
        if last.key(x) != last.key(old):
            raise ValueError("Wrong challenge")
        r = last.compare(
            str(i),
            old,
            from_wkt(x["reference"]),
            from_wkt(x["start"]),
            x["g"],
            saved["challenge"].get(str(i)),
        )
        r.update(kind=x["kind"], foliage=old["foliage"], focus=old["focus"])
        rows.append(r)
    stats = last.groups(rows)
    stats["focus"] = totals([r for r in rows if r["focus"]])
    print("canopy", stats["canopy"])
    print("stairs", stats["stairs"])
    write(OUT / "challenge.json", dict(model=model, trials=rows, totals=stats))
    rows = []
    for i, (old, (uid, (p, _, g, ref))) in enumerate(
        zip(read(PREVIOUS / "sensitivity.json")["trials"], variants(), strict=True)
    ):
        if (old["id"], old["vertex"], old["direction"]) != uid:
            raise ValueError("Wrong shift")
        r = last.compare(str(i), old, ref, p, g, saved["sensitivity"].get(str(i)))
        r["direction"] = uid[-1]
        rows.append(r)
    stats = totals(rows)
    print("shifted", stats)
    write(OUT / "sensitivity.json", dict(model=model, trials=rows, totals=stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "score"])
    globals()[parser.parse_args().action]()
