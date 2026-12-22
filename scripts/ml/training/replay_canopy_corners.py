"""Replay canopy proposals on frozen Vicmap outlines and complete survey roofs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from ..roof_association import occluded_corners
from ..roof_level_support import mag, sample
from ..roof_missing_wings import unit
from .replay_footprint_parts import LOCAL, PRIOR, exterior, footprint, polygon, splits
from .replay_wing_continuity import aggregate, measure
from .train_footprint_parts import GROUPS
from .train_roof_association import OUT as BASE
from .train_roof_association import PREV
from .train_wing_continuity import digest, read, roster, survey, write

OUT = BASE / "eave"


def envelopes(p, candidates):
    # Preserve the measured footprint. The outer envelope may include area
    # for which there is no evidence of a specific level or internal seam.
    def fill(include_weak):
        parts = [x["ring"] for x in candidates if include_weak or x["status"] == "projected"]
        if not parts:
            return p
        result = footprint(p, parts)
        if result.geom_type != "Polygon" or result.interiors or p.difference(result).area > 1.0e-6:
            raise ValueError("Invalid envelope")
        return result.simplify(1.0e-8)

    return dict(prior=p, projected=fill(False), alternative=fill(True))


def propose(p, rgb, off, g):
    patches = occluded_corners(translate(p, *off), rgb, g)
    for patch in patches:
        patch["ring"] = (np.array(patch["ring"]) - off).tolist()
        patch["inferred"] = patch["ring"][1]
    return patches


def freeze():
    cv2.setNumThreads(1)
    ids = splits()
    previous = read(BASE / "predictions.json")
    src = read(PREV / "predictions.json")
    if (
        previous["source"] != digest(PREV / "predictions.json")
        or digest(BASE / "predictions.json") != read(BASE / "results.json")["predictions"]
    ):
        raise ValueError("Stale prediction archive")
    changed = {}
    for k, y in previous["rows"].items():
        source = src["rows"][k]
        f = source["frame"]
        path = PREV / f["src"]
        if k in ids or digest(path) != y["source"] or f["offset"] != y["origin"]:
            raise ValueError("Wrong frame or split")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        p = polygon(y["footprint"])
        patches = propose(p, rgb, np.asarray(y["origin"]), source["g"])
        if patches:
            out = envelopes(p, patches)
            changed[k] = dict(
                patches=patches,
                photo=y["source"],
                before=exterior(p),
                projected=exterior(out["projected"]),
                alternative=exterior(out["alternative"]),
            )
    count = len(previous["rows"])
    if count != 190:
        raise ValueError("Wrong local set")
    write(
        OUT / "predictions.json",
        dict(base=digest(BASE / "predictions.json"), count=count, changes=changed),
    )
    print("Local proposals", len(changed), "of", count)


def simulated_cuts(p, rgb, g):
    """Simulate a 2 m cut at one green corner at a time. Pixels are unchanged.
    Green is a proxy that can include lawn. The input eaves keep their true bearings.
    """
    coords = np.array(p.exterior.coords[:-1])
    dx, dy = np.mgrid[-1:1.01:0.125, -1:1.01:0.125]
    pixels = sample(rgb, coords[:, None, None] + np.stack([dx, dy], axis=2) / g)
    leaf = pixels[:, :, :, 1] - pixels[:, :, :, [0, 2]].mean(3)
    for i in np.flatnonzero((leaf > 0.045).mean((1, 2)) >= 0.3):
        seq = np.roll(coords, -i, axis=0)
        tip = seq[0]
        ab = seq[[-1, 1]] - tip
        u, v = unit(ab)
        if np.min(mag(ab)) * g < 5 or abs(u @ v) > 0.12:
            continue
        a, b = tip + 2 * unit(ab) / g
        clipped = Polygon(np.vstack([a, a + b - tip, b, seq[1:]]))
        if not clipped.is_valid or clipped.difference(p).area > 1e-6:
            continue
        yield int(i), clipped


def clipped_trials(p, rgb, g):
    for i, clipped in simulated_cuts(p, rgb, g):
        corners = occluded_corners(clipped, rgb, g)
        output = envelopes(clipped, corners)["projected"]
        missing = p.difference(output).area * g * g
        extra = output.difference(p).area * g * g
        yield dict(
            vertex=int(i),
            recovered=bool(missing < 0.01 and extra < 0.01),
            missing=missing,
            extra=extra,
        )


def survey_case(row):
    cv2.setNumThreads(1)
    info = survey(row)
    if not info or row["reference"]["policy"] not in ("separate", "intact"):
        return
    p, low, rgb, g, _ = info
    corners = occluded_corners(p, rgb, g)
    secondary = low is not None and low.area * g * g >= 1
    truth = p.union(low) if secondary else p
    for c in corners:
        shape = Polygon(c["ring"])
        c["inside"] = shape.intersection(truth).area / shape.area
    return dict(
        id=row["input"]["id"],
        mixed=bool(secondary),
        patches=corners,
        trials=list(clipped_trials(p, rgb, g)),
    )


def controls():
    # The same complete primary outlines used by the earlier attachment
    # benchmark. They measure overextension, not recall on clipped inputs.
    splits()
    baseline = read(BASE / "survey.json")
    result = {}
    with ProcessPoolExecutor(4) as pool:
        for group in GROUPS[2:]:
            rows = [
                r for r in pool.map(survey_case, (s for _, s in roster(group)), chunksize=16) if r
            ]
            counts = baseline["groups"][group]["stats"]
            if len(rows) != counts["roofs"] or sum(r["mixed"] for r in rows) != counts["mixed"]:
                raise ValueError("Survey set changed")
            changed = [r for r in rows if r["patches"]]
            trials = [dict(id=r["id"], **t) for r in rows for t in r["trials"]]
            result[group] = dict(
                roofs=len(rows), mixed=counts["mixed"], changes=changed, trials=trials
            )
            print(
                group,
                len(rows),
                "changed",
                len(changed),
                "clipped",
                len(trials),
                "recovered",
                sum(x["recovered"] for x in trials),
            )
    write(OUT / "controls.json", dict(source=digest(BASE / "survey.json"), groups=result))


def score():
    lock = read(OUT / "predictions.json")
    prev = read(BASE / "results.json")
    if (
        digest(BASE / "predictions.json") != lock["base"]
        or digest(BASE / "cases.json") != prev["cases"]
        or digest(LOCAL / "local-labels.json") != prev["references"]
        or digest(PRIOR / "skipped.json") != prev["queue"]
    ):
        raise ValueError("Stale comparison")
    base = read(PREV / "predictions.json")["rows"]
    data = read(BASE / "cases.json")
    changes = []
    for row in data:
        k = row["id"]
        m = lock["changes"].get(k)
        truth = Polygon(row["ref"], row["refHoles"])
        g = base[k]["g"]
        before = Polygon(row["after"], row["holes"])
        shapes = envelopes(before, m["patches"] if m else [])
        metrics = {name: measure(row, p, truth, g, None) for name, p in shapes.items()}
        for field in ("iou", "falseAddition", "recovered", "share"):
            if abs(metrics["prior"][field] - row["metrics"]["new"][field]) > 1e-7:
                raise ValueError("Baseline changed")
        row["metrics"] = metrics
        if m:
            if not before.equals(Polygon(m["before"])) or not all(
                shapes[key].equals(Polygon(m[key])) for key in ("projected", "alternative")
            ):
                raise ValueError("Frozen outline changed")
            delta = []
            for patch in m["patches"]:
                p = Polygon(patch["ring"])
                delta.append(
                    dict(
                        **patch,
                        inside=p.intersection(truth).area * g * g,
                        outside=p.difference(truth).area * g * g,
                    )
                )
            changes.append(
                dict(
                    m,
                    patches=delta,
                    metrics=metrics,
                    src="../" + row["src"],
                    **{
                        k: row[k]
                        for k in (
                            "code",
                            "size",
                            "offset",
                            "main",
                            "parts",
                            "target",
                            "ref",
                            "refHoles",
                            "title",
                            "id",
                        )
                    },
                )
            )
            print(
                row["code"],
                [
                    (name, round(v["iou"] * 100, 3), round(v["share"] * 100, 2))
                    for name, v in metrics.items()
                ],
            )
    stats = {}
    for group, n in [("edited", 56), ("accepted", 134)]:
        views = [r for r in data if r["group"] == group]
        if len({v["id"] for v in views}) != n:
            raise ValueError("Invalid group")
        stats[group] = {
            name: aggregate(views, name) for name in ("prior", "projected", "alternative")
        }
        for method, v in stats[group].items():
            print(
                group,
                method,
                round(v["iou"] * 100, 4),
                v["missed"],
                v["falseAddition"],
                round(v["missingM2"], 3),
                round(v["excessM2"], 3),
            )
    if len(changes) != len(lock["changes"]) or len(data) != lock["count"]:
        raise ValueError("Incomplete replay")
    out = dict(
        stats=stats,
        cases=changes,
        source=digest(OUT / "predictions.json"),
        references=prev["references"],
        queue=prev["queue"],
    )
    write(OUT / "results.json", out)
    (OUT / "data.js").write_text(
        "const review=" + json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["predict", "score", "controls"])
    {"predict": freeze, "score": score, "controls": controls}[parser.parse_args().mode]()
