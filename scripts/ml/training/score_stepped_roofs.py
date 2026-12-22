"""Freeze paired automatic eaves and fold drawings, then score sealed roofs once."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import scale
from shapely.geometry import Polygon

from .. import pitch_outlet_model, small_roof_elbows, stepped_roof
from .small_eave_returns import digest, metric, read, write
from .stepped_roof_samples import REPORT, WORK
from .valley_span_metrics import measure


def shell(p):
    return Polygon(p["ring"], p.get("holes", []))


def outline(poly):
    return dict(ring=list(poly.exterior.coords), holes=[list(h.coords) for h in poly.interiors])


def drawn(graph):
    return [line["points"] for line in graph["lines"] if line["kind"] == "valley"]


def lower(im):
    w, h = im.size
    padded = Image.new("RGB", (w + w % 2, h + h % 2))
    padded.paste(im)
    return padded.resize((padded.width // 2, padded.height // 2), Image.Resampling.BOX)


def folded(im, p, g):
    poly = scale(p, xfact=0.5, yfact=0.5, origin=(0, 0))
    low = lower(im)
    return pitch_outlet_model.predict(low, poly, g * 2)


def review(im, p, g, graph, views):
    pts = (
        np.array([line["points"] for line in stepped_roof.valley_candidates(graph)]).reshape(
            -1, 2, 2
        )
        * 2
    )
    sc = stepped_roof.seam_scores(im, p, g, pts, views=views)
    return stepped_roof.inspect_seams(graph, 2 * g, sc)


def predict(row, split, mode):
    cv2.setNumThreads(1)
    folder = WORK / split
    uid = row["id"]
    image = folder / (uid + ".png")
    assert digest(image) == row["photo"]
    g = row["g"]
    im = Image.open(image).convert("RGB")
    store = folder / "predictions"
    if mode == "before":
        old, _ = small_roof_elbows.refine(im, shell(row), g)
        graph = folded(im, old, g)
        before = small_roof_elbows.review_bent_valleys(graph, g * 2)
        write(store / (uid + "-parent.json"), graph)
        result = {**outline(old), "valleys": drawn(before)}
    else:
        b = read(store / (uid + "-before.json"))
        old = shell(b)
        registered = read(folder / "views.json")[uid]
        views = []
        if registered["accepted"]:
            filename = folder / (uid + "-paired.png")
            assert digest(filename) == registered["sha256"]
            views = [Image.open(filename).convert("RGB")]
        seed = shell(row)
        method = (
            "seed"
            if old.equals_exact(seed, 1e-6)
            else small_roof_elbows.refine(im, seed, g)[1]["method"]
        )
        p, change = stepped_roof.refine(im, old, g, views=views, prior_method=method)
        count = change["returns"]
        old_graph = read(store / (uid + "-parent.json"))
        new_graph = folded(im, p, g) if count and not p.equals_exact(old, 0.001) else old_graph
        graph = review(im, p, g, new_graph, views)
        fixed = review(im, old, g, old_graph, views)
        result = {
            **outline(p),
            "changes": count,
            "method": change["method"],
            "paired": bool(views),
            "valleys": drawn(graph),
            "fixedEaveValleys": drawn(fixed),
            "stepReview": graph.get("stepReview", {}),
            "beforeStepReview": fixed.get("stepReview", {}),
        }
    write(store / (uid + "-" + mode + ".json"), result)
    return uid


def fingerprints(split):
    return dict(
        views=digest(WORK / split / "views.json"),
        weights=digest(stepped_roof.WEIGHTS),
        engine=digest(Path(stepped_roof.__file__)),
        card=digest(stepped_roof.WEIGHTS.with_suffix(".json")),
    )


def status(split, mode):
    inputs = read(WORK / split / "inputs.json")
    frozen = fingerprints(split) if mode == "after" else {}
    if mode == "after":
        if split in ("test", "junctions", "confirmation"):
            train = read(REPORT / "training.json")
            assert not (
                {r["id"] for r in inputs} & set(train["trainingRoofs"] + train["validationRoofs"])
            )
            other = {
                r["tile"]
                for which in ("train", "validation")
                for r in read(WORK / which / "inputs.json")
            }
            assert not ({r["tile"] for r in inputs} & other)
        write(REPORT / (split + "-model-freeze.json"), frozen)
    f = partial(predict, split=split, mode=mode)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for idx, _ in enumerate(pool.map(f, inputs, chunksize=1), 1):
            if idx % 20 == 0:
                print(split, mode, idx, flush=True)
    folder = WORK / split / "predictions"
    files = {r["id"]: digest(folder / (r["id"] + "-" + mode + ".json")) for r in inputs}
    seal = dict(inputs=digest(WORK / split / "inputs.json"), drawings=files)
    if mode == "after":
        assert frozen == fingerprints(split)
        seal.update(frozen)
    write(REPORT / (split + "-" + mode + "-seal.json"), seal)


def stats(truth, pred, g):
    q = measure((np.array(truth) * g).tolist(), [np.array(line) * 2 * g for line in pred])
    return dict(
        missed=q["marked"] - len(q["matches"]),
        false=q["drawn"] - len(q["matches"]),
        matched=len(q["matches"]),
        marked=q["marked"],
        full=len(q["whole"]),
        coveredM=q["coveredM"],
        markedM=q["markedM"],
    )


def grade(split):
    folder = WORK / split
    seal = {m: read(REPORT / (split + "-" + m + "-seal.json")) for m in ("before", "after")}
    for s in seal.values():
        assert digest(folder / "inputs.json") == s["inputs"]
    assert seal["after"]["weights"] == digest(stepped_roof.WEIGHTS)
    assert seal["after"]["engine"] == digest(Path(stepped_roof.__file__))
    assert seal["after"]["card"] == digest(stepped_roof.WEIGHTS.with_suffix(".json"))
    answers = read(folder / "answers.json")
    result = []
    for row in read(folder / "inputs.json"):
        uid = row["id"]
        ref = answers[uid]
        stats_row = dict(id=uid, group=ref["group"])
        for m, s in seal.items():
            file = folder / "predictions" / (uid + "-" + m + ".json")
            assert digest(file) == s["drawings"][uid]
            p = read(file)
            stats_row[m] = dict(
                eave=metric(shell(ref), shell(p), row["g"]),
                valley=stats(ref["valleys"], p["valleys"], row["g"]),
            )
            if m == "after":
                stats_row["fixedEave"] = stats(ref["valleys"], p["fixedEaveValleys"], row["g"])
        result.append(stats_row)
    write(REPORT / (split + "-scores.json"), result)
    for m in ("before", "after"):
        e = {
            k: sum(r[m]["eave"][k] for r in result) for k in ("marked", "hits", "misses", "extras")
        }
        v = {k: round(sum(r[m]["valley"][k] for r in result), 2) for k in result[0][m]["valley"]}
        print(split, m, e, v, flush=True)
    print(
        "after at fixed eave",
        {k: round(sum(r["fixedEave"][k] for r in result), 2) for k in result[0]["fixedEave"]},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "test", "junctions", "confirmation"))
    parser.add_argument("mode", choices=("before", "after", "grade"))
    args = parser.parse_args()
    if args.mode == "grade":
        grade(args.split)
    else:
        status(args.split, args.mode)
