"""Replay the frozen damage challenge without using the damaged side as a hint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..roof_level_support import segments
from ..roof_wing_edges import refit
from . import check_wing_edges as earlier
from .replay_step_chain import infer
from .train_step_chain import OUT, PREVIOUS, WORK, digest, read, roster, split_check, survey, write


def measure(p, start, q, g):
    add = q.difference(start)
    target = p.difference(start)
    gain = add.intersection(target).area
    return dict(
        missing=p.difference(q).area * g * g,
        extra=q.difference(p).area * g * g,
        iou=p.intersection(q).area / p.union(q).area,
        hit=target.area > 1e-6 and gain >= 0.65 * max(add.area, target.area),
        false=add.area * g * g > 0.01 and gain < 0.65 * add.area,
        share=gain / target.area if target.area > 1e-6 else 0.0,
    )


def initial(row):
    info = survey(row)
    if not info or row["reference"]["policy"] not in ("intact", "separate"):
        return []
    p, _, rgb, g, seed = info
    cases = []
    lines = None
    for kind, i, crop in earlier.attempts(p, rgb, g, seed):
        if (
            not crop.is_valid
            or crop.area < 0.60 * p.area
            or crop.symmetric_difference(p).area * g * g < 1
        ):
            continue
        if lines is None:
            lines = segments(rgb, g)
        _, patches = earlier.prior.compare(crop, rgb, g, lines)
        start = earlier.prior.base.envelopes(crop, patches)["projected"]
        change = None if patches else refit(crop, rgb, g, earlier.params, lines)
        old = change[0] if change else start
        cases.append(
            dict(
                id=row["input"]["id"],
                kind=kind,
                vertex=i,
                g=g,
                image=row["input"]["image"],
                protected=bool(patches),
                previous=change[1]["route"] if change else None,
                reference=p.wkt,
                start=start.wkt,
                old=old.wkt,
                before=measure(p, start, old, g),
            )
        )
    return cases


def key(r):
    return r["id"], r["kind"], r["vertex"]


def prepare():
    roster_hash = split_check()
    prev = read(PREVIOUS / "challenge.json")
    if prev["source"] != digest(PREVIOUS / "model.json") or prev["split"] != roster_hash:
        raise ValueError("Stale challenge")
    expected = {key(r): r for r in prev["trials"]}
    ids = {k[0] for k in expected}
    rows = []
    with ProcessPoolExecutor(4, initializer=earlier.start) as pool:
        for group in earlier.prior.base.GROUPS[2:]:
            data = (s for _, s in roster(group) if s["input"]["id"] in ids)
            for result in pool.map(initial, data, chunksize=6):
                for case in result:
                    old = expected.pop(key(case))
                    before = case["before"]
                    if (
                        old["hit"] != before["hit"]
                        or old["false"] != before["false"]
                        or abs(old["new"]["iou"] - before["iou"]) > 1e-8
                    ):
                        raise ValueError("Cannot reproduce previous result", key(case))
                    rows.append(case)
            print(group, len(rows))
    if expected:
        raise ValueError("Missing tests")
    WORK.mkdir(parents=True, exist_ok=True)
    write(WORK / "baseline.json", dict(rows=rows, earlier=digest(PREVIOUS / "challenge.json")))


def totals(rows):
    out = dict(
        trials=len(rows),
        roofs=len({r["id"] for r in rows}),
        changes=sum(r["evidence"] is not None for r in rows),
        worse=sum(r["after"]["iou"] < r["before"]["iou"] - 1e-7 for r in rows),
    )
    for mode in ["before", "after"]:
        out[mode] = dict(
            missed=sum(not r[mode]["hit"] for r in rows),
            false=sum(r[mode]["false"] for r in rows),
            iou=float(np.mean([r[mode]["iou"] for r in rows])),
            missingM2=sum(r[mode]["missing"] for r in rows),
            excessM2=sum(r[mode]["extra"] for r in rows),
        )
    return out


def foliage_fraction(r, p):
    """Visible greenness along the true eave for stratification after scoring."""
    from ..roof_canopy import greenery
    from ..roof_level_support import sample
    from ..roof_step_chain import frame

    a = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        a = a[::-1]
    a = np.roll(a, -r["vertex"], axis=0)
    q, basis = frame(a, r["g"])
    xy = np.linspace(q[:6:2], q[1:6:2], 27).reshape(-1, 2)
    pts = a[0] + (xy[:, None] + np.linspace([0, -0.85], [0, 0.85], 9)) @ basis / r["g"]
    photo = cv2.imread(r["image"]["path"])[:, :, ::-1].copy()
    return float(greenery(sample(photo, pts)).mean())


def check():
    from shapely import from_wkt, set_precision

    saved = read(WORK / "baseline.json")
    if saved["earlier"] != digest(PREVIOUS / "challenge.json"):
        raise ValueError("Baseline changed")

    def stream():
        for j, r in enumerate(saved["rows"]):
            if r["protected"]:
                continue
            path = Path(r["image"]["path"])
            if digest(path) != r["image"]["sha256"]:
                raise ValueError("Changed aerial")
            rgb = cv2.imread(str(path))[:, :, ::-1].copy()
            yield j, (from_wkt(r["old"]), rgb, r["g"], (), None)

    predictions = dict(infer(stream()))
    cases = []
    stable = []
    for i, r in enumerate(saved["rows"]):
        p = from_wkt(r["reference"])
        start = from_wkt(r["start"])
        old = from_wkt(r["old"])
        new, ev = predictions.get(i) or (old, None)
        g = r["g"]
        after = measure(p, start, new, g)
        # Repeat both sides on a 0.1 mm grid. Almost coincident points can
        # otherwise cause an invalid area identity in a floating overlay.
        truth, original, prior, result = [
            set_precision(shape, 0.0001 / g) for shape in (p, start, old, new)
        ]
        verified = dict(
            before=measure(truth, original, prior, g), after=measure(truth, original, result, g)
        )
        stable.append(dict(id=r["id"], kind=r["kind"], evidence=ev, **verified))
        cases.append(
            dict(
                id=r["id"],
                kind=r["kind"],
                vertex=r["vertex"],
                previous=r["previous"],
                foliage=foliage_fraction(r, p) if r["kind"] == "stairs" else None,
                checked=verified,
                before=r["before"],
                after=after,
                evidence=ev,
                outline=list(new.exterior.coords) if ev else None,
            )
        )
    summary = {
        kind: totals([r for r in cases if r["kind"] == kind]) for kind in ["stairs", "canopy"]
    }
    print(summary)
    write(
        OUT / "challenge.json",
        dict(
            earlier=saved["earlier"],
            source=digest(OUT / "model.json"),
            split=split_check(),
            totals=summary,
            gridMetres=0.0001,
            verified={k: totals([r for r in stable if r["kind"] == k]) for k in summary},
            trials=cases,
        ),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("command", choices=["prepare", "check"])
    (prepare if arg.parse_args().command == "prepare" else check)()
