"""Apply the pre-existing no-move fallback and isolate the raw contour diagnostic.

Run as a module with --write once, then without flags for a read-only replay.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import judge_straight_runs as scoring
from . import run_straight_runs as run
from .fit_straight_runs import OLD, OUT, WORK, digest, measure, model, raster, read, save, src

PRED = WORK / "retained.json"
SEAL = OUT / "retained-lock.json"
RET = OUT / "retained.json"


def compact():
    # The change-bearing policy failed its predeclared corner test. Disable it for the whole set.
    for r, t in zip(
        (r for r in read(run.OUTPUT) if r["group"] == "local"),
        src.observations()["local"],
        strict=True,
    ):
        if r["code"] != t["code"]:
            raise ValueError("Input pairing")
        p = src.source.poly(r["shapes"]["before"])
        g = r["g"]
        q = model.clean(p, g)
        if model.count(q) > model.count(p) or (q ^ p).area * g * g > 0.0001:
            raise ValueError("More than round-off")
        initial, _, d = src.load_case(t)
        # Count raw curves and the vector layer AFTER the same initial locator, separately from saved shapes.
        raw = d["field"][:, :, 0] > 0.5
        if p.equals(initial):
            preview = r["shapes"]["full"]
        else:
            shapes, _ = model.predict(initial, g, d, read(run.FIT)["price"])
            preview = src.source.dump(shapes["full"])
        yield dict(
            code=r["code"],
            kind=r["kind"],
            g=g,
            shapes=dict(before=r["shapes"]["before"], after=src.source.dump(q)),
            raw=scoring.count_mask(raw),
            preview=preview,
        )


def assess(rows):
    report = read(scoring.REPORT)
    details = read(scoring.DETAIL)
    pool = {z["code"]: (g, z) for g in ("edited", "accepted") for z in details[g]}
    accepted = defaultdict(list)
    visual = defaultdict(list)
    for r, t in zip(rows, src.observations()["local"], strict=True):
        key = r["code"]
        group, s = pool.pop(key)
        y = src.source.poly(s["truth"])
        one = scoring.judge.score(r, y, s["number"])
        p, q = [src.source.poly(r["shapes"][k]) for k in ("before", "after")]
        loss = scoring.protect.loss(p, q, y, r["g"])
        if loss["lost"]:
            raise ValueError("Retained corner")
        for name, shape in [("before", p), ("after", q)]:
            one["values"][name]["edges"] = model.count(shape)
        accepted[group].append(one)
        _, _, d = src.load_case(t)
        mark = raster(y, d)
        preview = src.source.poly(r["preview"])
        if t["code"] != key:
            raise ValueError("Pairing")
        visual[group].append(
            [
                r["raw"],
                model.count(preview),
                measure(d["field"][:, :, 0] > 0.5, mark),
                measure(raster(preview, d), mark),
            ]
        )
    if pool:
        raise ValueError("Targets left")
    stats = {}
    for group, batch in accepted.items():
        x = scoring.judge.metrics(batch)
        for k, v in x.items():
            v["edges"] = sum(z["values"][k]["edges"] for z in batch)
        if any(x["before"][k] != report["groups"][group]["before"][k] for k in x["before"]):
            raise ValueError("Parent difference")
        if x["after"]["lost"] or x["after"]["falseAdd"] or x["after"]["falseCut"]:
            raise ValueError("Discard compacted version")
        v = np.array(visual[group])
        x["maskDiagnostic"] = dict(
            pixelLines=int(v[:, 0].sum()),
            fittedLines=int(v[:, 1].sum()),
            pixelIoU=float(v[:, 2].mean()),
            fittedIoU=float(v[:, 3].mean()),
            worse=int((v[:, 3] < v[:, 2]).sum()),
        )
        stats[group] = x
    return stats


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--write", action="store_true")
    a = args.parse_args()
    src.init()
    if read(run.LOCK)["files"] != run.inputs() or read(run.LOCK)["predictions"] != digest(
        run.OUTPUT
    ):
        raise ValueError("Broken seal")
    if not a.write:
        run.replay()
        result, summary = scoring.evaluate()
        if json.loads(json.dumps(result)) != read(scoring.DETAIL) or summary != read(
            scoring.REPORT
        ):
            raise ValueError("Replay drift")
    rows = json.loads(json.dumps(list(compact())))
    if a.write:
        save(PRED, rows)
    seal = {
        str(f): digest(f)
        for f in (
            Path(__file__),
            PRED,
            scoring.REPORT,
            scoring.DETAIL,
            run.LOCK,
            OLD / "surfaces.json",
        )
    }
    if a.write:
        save(SEAL, seal)
    if read(SEAL) != seal or read(PRED) != rows:
        raise ValueError("Compaction drift")
    stats = assess(rows)
    if a.write:
        save(RET, stats)
    if read(RET) != stats:
        raise ValueError("Score drift")
    for group, s in stats.items():
        print(group, s["after"], s["maskDiagnostic"])


if __name__ == "__main__":
    main()
