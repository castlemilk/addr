"""Rebuild local outlines without opening references, then compare frozen polygons."""

import argparse
import json
from collections import Counter

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_level_support import edge_support, segments
from ..roof_missing_wings import proposals
from ..roof_wing_continuity import (
    eligible,
    evaluate_candidates,
    evidence,
    refit_main,
    return_support,
    wing_features,
)
from .check_wing_continuity import weights
from .replay_level_support import DRAWINGS, FRAMES, LOCAL, SUPPORT, polygon, source
from .train_wing_continuity import LEVELS, OUT, digest, image, infer, read, write


def visible_edges(lines, geom, g):
    pts = np.array(geom.exterior.coords[:-1])
    lengths = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)
    return float(np.average(edge_support(lines, pts, g), weights=np.roll(lengths, -1)))


def replay(row, frame, prev, prior, p, model, heads, selector):
    g = prev["g"]
    rgb = np.asarray(image(row))
    if (
        prev["photo"] != row["image"]["sha256"]
        or prior["photo"] != prev["photo"]
        or prev["g"] != row["metresPerPixel"]
    ):
        raise ValueError("Wrong source")
    offset = np.zeros(2, dtype=int)
    full = rgb
    if frame:
        full, offset = source(frame, True)
        full = full[:, :, ::-1].copy()
        h, w = rgb.shape[:2]
        x, y = offset
        if frame["frame"] != row["sourceFrame"] or not np.array_equal(
            full[y : y + h, x : x + w], rgb
        ):
            raise ValueError("Wider aerial is not in the original frame")
    if list(full.shape[:2][::-1]) != prior["size"] or prior["offset"] != offset.tolist():
        raise ValueError("Context changed")
    keep = dict(
        route="retained" if prior["index"] is not None else "keep",
        ring=prior["ring"],
        index=prior["index"],
        panels=prior["panels"],
        options=[],
    )
    if prior["index"] is not None or p.interiors:
        return keep
    lines = segments(full, g) - offset
    if prior["panels"]:
        fit = refit_main(p, prior["panels"], lines, g)
        if fit:
            ring = fit.pop("ring")
            fit["edgeSupport"] = [visible_edges(lines, shape, g) for shape in (p, Polygon(ring))]
            keep.update(route="refit", ring=ring, fit=fit)
        else:
            keep.update(route="separate")
        return keep
    patches = proposals(rgb, p, g)
    old = []
    for i, (opt, b, sc) in enumerate(zip(patches, prev["options"], prior["scores"], strict=True)):
        if opt.kind != b["kind"] or not np.allclose(opt.points, b["points"], rtol=0, atol=1e-6):
            raise ValueError("Candidate drift")
        old.append((i, opt, *sc[:2]))
    choices, x = evaluate_candidates(p, lines, full, offset, g, old)
    if not choices:
        return keep
    candidates = [z for z in choices if z["kind"] == "wing"]
    if candidates:
        crops = [patches[z["index"]] for z in candidates]
        raw = wing_features(rgb, g, p, crops, segments(rgb, g))
        for z, value, features in zip(candidates, infer(raw, selector), raw, strict=True):
            z["returns"] = return_support(features[-13:])
            z["selector"] = float(value)
            z["imageScore"] = prev["options"][z["index"]]["score"]
    prob, risk = [infer(x, h) for h in heads]
    for z, a, b in zip(choices, prob, risk, strict=True):
        z.update(prob=float(a), risk=float(b), score=evidence(z, a, b))
    keep["options"] = choices
    ok = [z for z in choices if eligible(z, model["floors"])]
    if ok:
        win = max(ok, key=lambda z: z["score"])
        keep.update(route=win["kind"], index=win.get("index"), ring=win["ring"])
    return keep


def freeze():
    cv2.setNumThreads(1)
    model = read(OUT / "model.json")
    prior = read(LEVELS / "predictions.json")
    if (
        digest(LEVELS / "predictions.json") != read(LEVELS / "results.json")["frozen"]
        or prior["before"] != digest(SUPPORT / "predictions.json")
        or prior["frames"] != digest(FRAMES)
        or model["fit"] != digest(OUT / "fit.json")
        or read(OUT / "selector.json")["sha256"] != digest(OUT / "selector.npz")
        or model["selector"] != digest(OUT / "selector.json")
    ):
        raise ValueError("Stale model or earlier run")
    heads = weights()
    selector = dict(np.load(OUT / "selector.npz"))
    ids = set()
    for group in ["train", "calibration", "survey", "repeat", "confirmation", "unseen"]:
        group_ids = read(LEVELS / (group + "-ids.json"))
        if ids.intersection(group_ids):
            raise ValueError("Shared roof")
        ids.update(group_ids)
    frames = {z["id"]: z for z in read(FRAMES)["cases"]}
    before = read(SUPPORT / "predictions.json")
    if before["baseline"] != digest(DRAWINGS):
        raise ValueError("Wrong drawing archive")
    drawings = read(DRAWINGS)
    rows = {}
    for row in read(LOCAL / "local-inputs.json"):
        k = row["id"]
        if k in ids or k in rows:
            raise ValueError("Unexpected roof overlap")
        p = polygon(drawings[k]["after"])
        result = replay(
            row,
            frames.get(k),
            before["predictions"][k],
            prior["rows"][k],
            p,
            model,
            heads,
            selector,
        )
        if not Polygon(result["ring"], p.interiors).is_valid:
            raise ValueError("Invalid drawing")
        rows[k] = result
    if len(rows) != 190 or rows.keys() != prior["rows"].keys():
        raise ValueError("Changed cohort")
    write(
        OUT / "predictions.json",
        dict(
            rows=rows,
            model=digest(OUT / "model.json"),
            baseline=digest(LEVELS / "predictions.json"),
        ),
    )
    print("Frozen", Counter(z["route"] for z in rows.values()), flush=True)


def measure(v, out, truth, g, choice):
    from .check_eave_choice import needs_inward_edit
    from .roof_review_checks import agreement

    original = Polygon(v["original"], v["holes"])
    a = out.difference(original)
    cut = original.difference(out)
    hit = a.intersection(truth).area
    changed = a.area > 1.0e-7
    false = changed and hit < 0.65 * a.area
    share = 0.0
    exact = chosen = False
    if v["target"]:
        target = Polygon(v["target"])
        useful = target.intersection(truth)
        share = min(1.0, a.intersection(useful).area / useful.area)
        exact = a.symmetric_difference(target).area < 1e-6 and cut.area < 1e-6
        if choice is not None:
            chosen = target.equals(Polygon(choice["points"]))
    return dict(
        **agreement(out, truth, g),
        changed=changed,
        chosen=chosen,
        exact=exact,
        share=share,
        falseAddition=false,
        recovered=changed and not false and share >= 0.65,
        added=hit * g * g,
        extra=(a.area - hit) * g * g,
        lost=cut.intersection(truth).area * g * g,
        largeOmission=needs_inward_edit(truth, out, g),
    )


def aggregate(rows, name):
    results = [v["metrics"][name] for v in rows]
    totals = {
        k: sum(r[k] for r in results)
        for k in (
            "falseAddition",
            "changed",
            "chosen",
            "exact",
            "recovered",
            "added",
            "extra",
            "lost",
            "largeOmission",
            "missingM2",
            "excessM2",
        )
    }
    totals["missed"] = dict(
        Counter(v["kind"] for v in rows if v["kind"] and not v["metrics"][name]["recovered"])
    )
    totals["iou"] = sum(r["iou"] for r in results) / len(rows)
    diff = [v["metrics"][name]["iou"] - v["metrics"]["prior"]["iou"] for v in rows]
    totals["better"] = sum(z > 1.0e-7 for z in diff)
    totals["worse"] = sum(z < -1.0e-7 for z in diff)
    return totals


def score():
    from .replay_level_support import PRIOR
    from .roof_review_checks import agreement

    lock = read(OUT / "predictions.json")
    previous = read(LEVELS / "results.json")
    if (
        lock["baseline"] != digest(LEVELS / "predictions.json")
        or lock["model"] != digest(OUT / "model.json")
        or previous["references"] != digest(LOCAL / "local-labels.json")
        or previous["queue"] != digest(PRIOR / "skipped.json")
    ):
        raise ValueError("Changed experiment inputs")
    labels = {z["id"]: z for z in read(LOCAL / "local-labels.json")}
    old = read(SUPPORT / "predictions.json")["predictions"]
    targets = {r["code"]: r for r in read(PRIOR / "skipped.json")}
    before = read(LEVELS / "predictions.json")["rows"]
    rows = []
    for v in read(LEVELS / "cases.json"):
        k = v["id"]
        truth = polygon(labels[k])
        if (
            not truth.equals(Polygon(v["ref"], v["refHoles"]))
            or before[k]["ring"] != v["after"]
            or labels[k]["group"] != v["group"]
        ):
            raise ValueError("Reference mismatch")
        if v["target"] and not Polygon(v["target"]).equals(Polygon(targets[v["code"]]["points"])):
            raise ValueError("Wrong target")
        z = lock["rows"][k]
        g = old[k]["g"]
        b = Polygon(v["after"], v["holes"])
        a = Polygon(z["ring"], v["holes"])
        choice = old[k]["options"][z["index"]] if z["index"] is not None else None
        previous_metrics = measure(v, b, truth, g, None)
        for field in ("iou", "recovered", "falseAddition"):
            if abs(previous_metrics[field] - v["metrics"]["new"][field]) > 1e-7:
                raise ValueError("Drift")
        new = measure(v, a, truth, g, choice)
        projection = visible = None
        if v["panels"]:
            cover = Polygon(v["panels"][0]["points"])
            projection = {
                key: agreement(shape.union(cover), truth, g)
                for key, shape in [("prior", b), ("new", a)]
            }
            visible = {
                key: agreement(shape.difference(cover), truth.difference(cover), g)
                for key, shape in [("prior", b), ("new", a)]
            }
            if z["route"] == "refit" and cover.intersection(a).area > 1.0e-6:
                raise ValueError("Joined the cover")
        metrics = dict(existing=v["metrics"]["existing"], prior=v["metrics"]["new"], new=new)
        delta = dict(
            inside=a.difference(b).intersection(truth).area * g * g,
            outside=a.difference(b).difference(truth).area * g * g,
            lost=b.difference(a).intersection(truth).area * g * g,
        )
        rows.append(
            {
                **v,
                "src": "../" + v["src"],
                "before": v["after"],
                "after": z["ring"],
                "route": z["route"],
                "metrics": metrics,
                "projection": projection,
                "visible": visible,
                "delta": delta,
                "fit": z.get("fit"),
            }
        )
        if not a.equals(b):
            print(
                v["code"],
                z["route"],
                round(100 * previous_metrics["iou"], 3),
                round(100 * new["iou"], 3),
                round(new["share"], 4),
                new["falseAddition"],
                delta,
            )
    stats = {}
    for group, size in (("edited", 56), ("accepted", 134)):
        pool = [v for v in rows if v["group"] == group]
        if len(pool) != size:
            raise ValueError("Inventory")
        stats[group] = {name: aggregate(pool, name) for name in ("existing", "prior", "new")}
        print(group, stats[group]["new"])
    write(OUT / "cases.json", rows)
    write(
        OUT / "results.json",
        dict(
            stats=stats,
            predictions=digest(OUT / "predictions.json"),
            references=previous["references"],
            queue=previous["queue"],
        ),
    )
    (OUT / "data.js").write_text(
        "const result="
        + json.dumps(dict(stats=stats, rows=rows), allow_nan=False, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "score", "all"])
    mode = ap.parse_args().stage
    if mode != "score":
        freeze()
    if mode != "predict":
        score()
