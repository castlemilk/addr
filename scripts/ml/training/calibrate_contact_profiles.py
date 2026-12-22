"""Calibrate on the validation buildings with untouched full footprints as controls."""

from pathlib import Path

import numpy as np
from shapely import from_wkt

from .. import roof_contact_review as model
from . import collect_contact_profiles as src
from .reserve_contact_check import OUT, digest, prev, read, write
from .score_lower_sections import measure
from .wall_validation import current


def scores(job, w):
    x, ij = src.load(job)
    values = model.predict(x, w)
    rows = src.collected(job)
    steps = np.cumsum(np.bincount(ij[:, 0], minlength=len(rows)))
    for a, start, end in zip(rows, np.r_[0, steps[:-1]], steps, strict=True):
        yield a, ij[start:end, 1], x[start:end], values[start:end]


def weights():
    cfg = read(OUT / "fit.json")
    if digest(OUT / "contact.npz") != cfg["weights"] or cfg["featuresCode"] != digest(
        Path(src.contact.__file__)
    ):
        raise ValueError("Changed training data")
    return dict(np.load(OUT / "contact.npz"))


def calibration():
    w = weights()
    train = read(OUT / "fit.json")
    seen = set(train["roofs"])
    ctrl = current("validation")
    ids = set()
    rows = []
    for job in src.jobs("validation"):
        _, t, s, *_ = job
        if t in train["tiles"]:
            raise ValueError("Training tile")
        raw, neighbours, _ = prev.inputs(t, s)
        for a, y, (b, j, x, v) in zip(raw, prev.labels(t, s), scores(job, w), strict=True):
            r, old, _ = next(ctrl)
            uid = a["uid"]
            if uid in seen or not uid == r["uid"] == b["uid"] == y["uid"]:
                raise ValueError("Reused example")
            ids.add(uid)
            if not old:
                continue
            p = from_wkt(a["p"])
            near = neighbours[uid]
            options = model.candidates(p, b["bank"], 0.125, near, x, j, v, old)
            if not options:
                continue
            best = options[0]
            ref = from_wkt(y["reference"])
            metrics = measure(p, ref, best, 0.125, near)
            rows.append(
                dict(
                    uid=uid,
                    tile=t,
                    kind=y["kind"],
                    metrics=metrics,
                    **{
                        k: best[k]
                        for k in [
                            "corroborated",
                            "score",
                            "join",
                            "contact",
                            "fit",
                            "source",
                            "physical",
                            "area",
                            "relief",
                        ]
                    },
                )
            )
    if next(ctrl, None):
        raise ValueError("Incomplete evaluation")
    grid = []
    from itertools import product

    for physical, area, c in product((True, False), (0.0, 20.0, 30.0), (0.4, 0.6)):
        for i in range(7, 16):
            rule = dict(threshold=i * 0.05, contact=c, physical=physical, minArea=area)
            picks = [r for r in rows if model.choose([r], rule)]
            if not picks:
                continue
            ok = sum(r["metrics"]["recovered"] for r in picks)
            bad = sum(r["metrics"]["false"] for r in picks)
            grid.append(
                dict(
                    **rule,
                    n=len(picks),
                    hits=ok,
                    bad=bad,
                    tiles=len(set(r["tile"] for r in picks if r["metrics"]["recovered"])),
                    ids=len(set(r["uid"] for r in picks)),
                )
            )

    def select(budget):
        feasible = [
            r for r in grid if r["hits"] >= 5 and r["bad"] <= budget * r["n"] and r["tiles"] >= 2
        ]
        if not feasible:
            return
        return max(
            feasible,
            key=lambda r: (
                r["hits"] - 1.25 * r["bad"],
                r["hits"],
                r["tiles"],
                -r["contact"],
                r["threshold"],
            ),
        )

    options = [select(b) for b in (0.15, 0.25, 0.35, 0.5)]
    rule = next((x for x in options if x), None)
    broad = dict(threshold=0.45, contact=0.4, minArea=0.0, physical=False, alternatives=True)
    print("Candidates", len(rows), "roofs", len(ids), "review options", options)
    print(
        "Held alternatives",
        [
            (r["kind"], r["metrics"]["recovered"])
            for r in rows
            if r["corroborated"] and model.choose([r], broad)
        ],
    )
    write(OUT / "validation.json", dict(grid=grid, rows=rows, roofs=len(ids)))
    write(
        OUT / "policy.json",
        dict(
            rule=rule,
            wide=broad,
            limits=options,
            validation=digest(OUT / "validation.json"),
            version=model.versions(),
            weights=digest(OUT / "contact.npz"),
            calibration=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    calibration()
