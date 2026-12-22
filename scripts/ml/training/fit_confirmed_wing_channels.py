"""Select action-specific confirmation thresholds on separate calibration buildings."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image

from .. import roof_confirmed_wing_channels as model
from ..scene_training import atomic_json
from . import calibrate_roof_wing_layouts as initial
from . import confirmed_wing_roster as roster
from .prepare_parallel_folds import compressed, saved

line = initial.line
OUT, WORK = roster.OUT, roster.WORK


def path(job):
    return WORK / "calibration" / line.path(job).name


def packet(job):
    original = {r["id"]: r for r in saved(line.prep.fit.prev.fit.dev.path(job))["rows"]}
    tile = line.prep.fit.prev.fit.roster.tile_surface(job[1])
    out = []
    for r in saved(line.path(job))["rows"]:
        roof, g, _, h, _ = line.prep.fit.context(original[r["id"]], tile)
        q = dict(
            id=r["id"],
            tile=r["tile"],
            g=g,
            ref=r["ref"],
            ring=list(roof.exterior.coords),
            holes=[list(hole.coords) for hole in roof.interiors],
        )
        with Image.open(
            line.prep.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
        ) as im:
            for mode, surface in zip(line.MODES, (None, h), strict=True):
                base = r[mode]["graph"]
                seen, rows, checks = model.evidence(im, roof, g, base, surface)
                if seen != mode:
                    raise ValueError("Wrong calibration modality")
                q[mode] = dict(graph=base, rows=rows if checks else [], checks=checks)
        out.append(q)
    compressed(path(job), dict(code=model.signature(), rows=out))


def fit():
    jobs = [j for j in line.prep.fit.prev.fit.dev.batches() if j[0] == "calibration"]
    packs = [saved(path(j)) for j in jobs]
    rows = [r for p in packs for r in p["rows"]]
    ids = {r["id"] for r in rows}
    check = json.loads((roster.first.OUT / "training.json").read_bytes())
    if (
        ids != set(check["calibrationIds"])
        or len(ids) != len(rows)
        or any(p["code"] != model.signature() for p in packs)
    ):
        raise ValueError("Mixed weights or reused roof")
    rules = {}
    results = {}
    from shapely.geometry import Polygon

    for mode in line.MODES:
        cases = [
            (r, r[mode], line.measure(r, r[mode]["graph"]), Polygon(r["ring"], r["holes"]), {})
            for r in rows
            if r[mode]["checks"]
        ]
        best = None
        # Aerial withholding stays in review. A missing optical response cannot establish that an earlier valley is false.
        cuts = (None, 0.0, 0.12, 0.24, 0.34, 0.45, 0.56, 0.68, 0.80, 0.90)
        withdrawals = (None,) if mode == "aerial" else cuts
        for add, relabel, drop in product(cuts, cuts, withdrawals):
            policy = dict(add=add, relabel=relabel, withhold=drop)
            total = np.zeros((3, 4))
            actions = Counter()
            deferred = 0
            for r, b, base, roof, cache in cases:
                key = tuple(
                    (a, j) for a, _, j, s in b["checks"] if policy[a] is not None and s >= policy[a]
                )
                if key not in cache:
                    gr, active, pending = model.choose(
                        b["graph"], b["rows"], b["checks"], policy, r["g"]
                    )
                    if active and not model.previous.valid(gr, roof, r["g"]):
                        gr, active = b["graph"], []
                    cache[key] = (
                        line.measure(r, gr) - base if active else np.zeros((3, 4)),
                        active,
                        len(pending),
                    )
                d, ch, n = cache[key]
                total += d
                actions.update(ch)
                deferred += n
            if not initial.safe(total):
                continue
            valley = total[-1]
            # Prefer valley recoveries and complete length, including the cost of extra false strokes.
            val = (
                8 * valley[0]
                + valley[3]
                + 0.20 * valley[2]
                - 2.8 * valley[1]
                + 0.50 * line.prep.model.merit(total.sum(0))
            )
            key = (
                float(val),
                -sum(actions.values()),
                tuple(1.1 if p is None else p for p in (add, relabel, drop)),
            )
            if best is None or key > best[0]:
                best = (
                    key,
                    policy,
                    dict(delta=total.tolist(), actions=dict(actions), review=deferred),
                )
        rules[mode] = best[1]
        results[mode] = best[2]
        print(mode, rules[mode], results[mode], flush=True)
    atomic_json(
        OUT / "calibration.json", dict(calibrationIds=sorted(ids), policy=rules, results=results)
    )
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            policy=rules,
            calibration=model.DIGEST(OUT / "calibration.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        jobs = [j for j in line.prep.fit.prev.fit.dev.batches() if j[0] == "calibration"]
        with ProcessPoolExecutor(4, initializer=line.prep.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, jobs))
    else:
        fit()
