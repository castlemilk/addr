"""Make immutable predictions before opening any of the evaluation references."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import from_wkt

from .. import roof_student_detector as live
from .cache_laser_student import signal
from .student_edge_cache import sides
from .student_photo_inputs import TEST, previous, values
from .student_reference_heights import measured
from .student_roof_data import DEST, WORK, digest, prev, read, write


def freeze(g, old, w):
    rows, x, codes = values(g)
    h = measured(g)
    edge = sides(g) if h is not None else None
    predicted = signal(g)
    if h is not None and len(h) != len(x):
        raise ValueError("Mismatched inputs")
    preds = []
    for r in rows:
        i = r.get("position")
        item = dict(uid=r["uid"], key=r["key"], base=r["baseline"])
        if i is None:
            none = dict(action="no proposal", pick=r["prior"], draft=None, score=None)
            item.update(control=none, photo=none, old=none, measured=none)
        else:
            args = (
                from_wkt(r["p"]),
                r["edge"],
                r["ring"],
                r["j"],
                r["g"],
                r["prior"],
                x[i],
                old,
                w,
            )
            guard = dict(clearance=r["clearance"], complete=g != "local", veto=r["veto"])
            primary = dict(
                laser=predicted[i], student=0.5 * (codes["student"][i] + codes["repeat"][i])
            )
            photo0, photo = live.apply(*args, **guard, **primary)
            if json.loads(json.dumps(photo0["pick"])) != r["baseline"]:
                raise ValueError("Photo baseline moved")
            _, control = live.apply(
                *args, **guard, control=(codes["control"][i] + codes["counterpart"][i]) * 0.5
            )
            before, after = live.apply(
                *args,
                **guard,
                h=h[i] if h is not None else None,
                sides=edge[i] if edge is not None else None,
                **primary,
            )
            item.update(control=control, photo=photo, old=before, measured=after)
            if g == "local" and any(
                item[k]["pick"] != r["prior"] for k in ("control", "photo", "old", "measured")
            ):
                raise ValueError("Incomplete local inventory")
        preds.append(item)
    print(g, Counter(a["measured"]["action"] for a in preds), flush=True)
    path = WORK / (g + "-sealed.json")
    write(path, preds)
    return dict(
        n=len(rows),
        inference=digest(path),
        input=digest(WORK / (g + "-photo.json")),
        heights=int(np.isfinite(h).all(1).sum()) if h is not None else 0,
    )


def sources():
    return dict(
        model=digest(DEST / "model.json"),
        reserve=digest(DEST / "reserve.json"),
        code=digest(Path(__file__)),
        engine=digest(Path(live.__file__)),
        parent=digest(prev.DEST / "predictions.json"),
    )


def run():
    old, w = previous.refined(), live.weights()
    records = {g: freeze(g, old, w) for g in TEST}
    prior = read(prev.DEST / "predictions.json")
    write(
        DEST / "predictions.json",
        dict(
            rows=prior["rows"],
            changes=prior["changes"],
            model=digest(DEST / "model.json"),
            base=digest(prev.DEST / "predictions.json"),
        ),
    )
    write(
        DEST / "freeze.json",
        dict(groups=records, source=sources(), local=digest(DEST / "predictions.json")),
    )


def verify():
    live.weights()
    rec = read(DEST / "freeze.json")
    if rec["source"] != sources() or rec["local"] != digest(DEST / "predictions.json"):
        raise ValueError("Changed model")
    for g, v in rec["groups"].items():
        if v["input"] != digest(WORK / (g + "-photo.json")) or v["inference"] != digest(
            WORK / (g + "-sealed.json")
        ):
            raise ValueError("Changed predictions")


if __name__ == "__main__":
    run()
