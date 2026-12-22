"""Choose pixel, line, and projecting-gable decisions on calibration roofs only."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_wing_layout_model as model
from ..scene_training import atomic_json
from . import fit_roof_wing_layouts as build
from .prepare_parallel_folds import compressed, saved

line = build.initial
OUT, WORK = build.OUT, build.WORK


def packet(job):
    orig = {r["id"]: r for r in saved(line.prep.source(job))}
    raw = saved(line.path(job))["rows"]
    table = []
    digest = model.DIGEST(model.optical.IMAGE)
    for r in raw:
        row = orig[r["id"]]
        g = r["g"]
        roof = Polygon(row["ring"], row["holes"])
        root = line.prep.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
        q = dict(id=r["id"], ring=row["ring"], holes=row["holes"])
        with Image.open(root) as im:
            pixels = model.optical.Crops(im, roof, g)
            for m in line.MODES:
                points = [o["points"] for o in r[m]["rows"]]
                q[m] = model.optical.predict(pixels.patches(points), digest).tolist()
        table.append(q)
    compressed(WORK / "optical-calibration" / (line.path(job).name), dict(sha=digest, rows=table))


def value(d):
    v = d[-1]
    total = d.sum(0)
    return (
        6 * v[0]
        - 1.7 * v[1]
        + 0.16 * v[2]
        + 0.65 * v[3]
        + 1.1 * total[0]
        - 0.5 * total[1]
        + 0.04 * total[2]
    )


def safe(d):
    v = d[-1]
    t = d.sum(0)
    return all(a[0] >= 0 and a[1] <= 0 and a[2] >= -1e-4 and a[3] >= 0 for a in (v, t))


class Case:
    def __init__(self, r, pixels, gables, mode, head):
        self.r = r
        self.mode = mode
        self.geo = Polygon(pixels["ring"], pixels["holes"])
        self.b = r[mode]
        self.raw = line.measure(r, self.b["graph"])
        self.tree = (
            model.parent_shape.estimates(self.b["x"], head)
            if len(self.b["rows"])
            else np.empty((0, 2))
        )
        self.px = np.asarray(pixels[mode]).reshape(-1, 3)
        self.gable = None
        opts = gables.get(mode, [])
        if opts:
            scores = model.merits(
                [q["x"] for q in opts], model.layouts(model.DIGEST(model.WEIGHTS))[mode]
            )
            best = np.argmax(scores)
            self.gable = float(scores[best]), np.asarray(opts[best]["delta"])
        self.cache = {}

    def branch(self, opts, policy):
        active = tuple(
            (a, s, j) for a, s, j in opts if policy.get(a) is not None and s >= policy[a]
        )
        if not active:
            return np.zeros((3, 4)), ()
        key = tuple((a, j) for a, _, j in active)
        if key not in self.cache:
            new, actions = model.channels.apply(
                self.b["graph"], self.b["rows"], active, policy, self.r["g"]
            )
            self.cache[key] = (
                (line.measure(self.r, new) - self.raw, tuple(a for a, _ in actions))
                if actions and model.valid(new, self.geo, self.r["g"])
                else (np.zeros((3, 4)), ())
            )
        return self.cache[key]


def choose(cases, fraction):
    for c in cases:
        c.cache = {}
    options = [
        model.channels.actions(c.b["rows"], model.combine(c.tree, c.px, fraction)) for c in cases
    ]
    zero = np.zeros((len(cases), 3, 4))
    families = []
    for a in line.ACTIONS:
        items = [(None, zero)]
        cuts = (
            np.r_[np.arange(0.08, 0.96, 0.035), 0.975, 0.988]
            if a != "withhold"
            else np.r_[np.arange(0.50, 0.97, 0.025), 0.975, 0.985, 0.995, 0.9995]
        )
        for cut in cuts:
            d = np.array([c.branch(o, {a: cut})[0] for c, o in zip(cases, options, strict=True)])
            if not np.any(d):
                continue
            if not any(np.array_equal(d, e) for _, e in items):
                items.append((float(cut), d))
        # Include a precise and a higher-recall population for the joint search.
        high = sorted(items[1:], key=lambda q: value(q[1].sum(0)), reverse=True)[:5]
        protect = sorted(
            items[1:],
            key=lambda q: (safe(q[1].sum(0)), q[1][:, -1, 0].sum(), -q[1][:, -1, 1].sum()),
            reverse=True,
        )[:4]
        for_gain = sorted(
            items[1:], key=lambda q: (q[1][:, -1, 3].sum(), q[1][:, -1, 2].sum()), reverse=True
        )[:2]
        subsets = {cut: d for cut, d in [items[0], *high, *protect, *for_gain]}
        families.append(list(subsets.items()))
    # A gable replaces individual line edits on that roof. Each alternative is still a whole drawing.
    gs = np.array([c.gable[0] if c.gable else -np.inf for c in cases])
    deltas = np.array([c.gable[1] if c.gable else np.zeros((3, 4)) for c in cases])
    gopts = [(None, np.zeros(len(cases), bool))]
    for cut in (
        -2.0,
        -1.0,
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        8.0,
        10.0,
        13.0,
        16.0,
        20.0,
        26.0,
        34.0,
    ):
        take = gs >= cut
        if take.any() and not any(np.array_equal(take, m) for _, m in gopts):
            gopts.append((cut, take))
    shortlist = []
    for comb in product(*families):
        cuts = tuple(c for c, _ in comb)
        preliminary = comb[0][1] + comb[1][1] + comb[2][1]
        base_delta = preliminary.sum(0)
        best = -1e9
        for _, take in gopts:
            d = base_delta + (deltas[take] - preliminary[take]).sum(0)
            metric = (
                value(d)
                - 15 * max(0, -d[-1, 0], d[-1, 1], -d.sum(0)[0], d.sum(0)[1])
                - 0.3 * max(0, -d[-1, 2])
            )
            best = max(best, metric)
        shortlist.append((best, cuts))
    trials = sorted(shortlist, key=lambda q: -q[0])[:36]
    tests = [t for _, t in trials]
    if (None, None, None) not in tests:
        tests.append((None, None, None))
    result = None
    for cuts in tests:
        policy = dict(zip(line.ACTIONS, cuts, strict=True))
        measured = [c.branch(o, policy) for c, o in zip(cases, options, strict=True)]
        delta = np.array([v for v, _ in measured])
        for cut, take in gopts:
            joint = delta.copy()
            joint[take] = deltas[take]
            d = joint.sum(0)
            if not safe(d):
                continue
            by = {
                t: joint[[c.r["tile"] == t for c in cases]].sum(0)
                for t in sorted({c.r["tile"] for c in cases})
            }
            # Downweight an operating point if one calibration area loses real channels.
            penalty = 3 * sum(max(0, -m[-1, 0]) for m in by.values())
            changed = int(take.sum()) + sum(
                bool(v) for v, t in zip([q[1] for q in measured], take, strict=True) if not t
            )
            rank = (value(d) - penalty, d[-1, 0], -changed)
            if result is None or rank > result[0]:
                actions = Counter(
                    a for (_, acts), t in zip(measured, take, strict=True) if not t for a in acts
                )
                if take.any():
                    actions["gable"] = int(take.sum())
                result = (
                    rank,
                    dict(actions=policy, pixels=fraction, gable=cut),
                    dict(
                        delta=d.tolist(),
                        changedRoofs=changed,
                        actions=dict(actions),
                        byArea={t: m.tolist() for t, m in by.items()},
                        calibrationMerit=rank[0],
                    ),
                )
    return result


def calibrate():
    jobs = [j for j in line.prep.fit.prev.fit.dev.batches() if j[0] == "calibration"]
    rows = [r for j in jobs for r in saved(line.path(j))["rows"]]
    packets = [saved(WORK / "optical-calibration" / line.path(j).name) for j in jobs]
    if any(p["sha"] != model.DIGEST(model.optical.IMAGE) for p in packets):
        raise ValueError("Wrong optical model")
    px = {r["id"]: r for p in packets for r in p["rows"]}
    ga = {r["id"]: r for j in jobs for r in saved(build.path(j))["rows"]}
    fit = json.loads((OUT / "training.json").read_bytes())
    if {r["id"] for r in rows} != set(fit["calibrationIds"]) or set(px) != set(
        fit["calibrationIds"]
    ):
        raise ValueError("Operating point used non-calibration roofs")
    comparison = {}
    rules = {}
    card = model.channels.registered()
    for mode in line.MODES:
        head = model.channels.heads(card["sha256"]["weights"])[mode]
        cases = [Case(r, px[r["id"]], ga.get(r["id"], {}), mode, head) for r in rows]
        trials = [choose(cases, fraction) for fraction in (0.0, 0.45, 0.8, 1.0)]
        best = max(trials, key=lambda q: (q[0], -q[1]["pixels"]))
        _, rules[mode], report = best
        comparison[mode] = dict(**report, byPixelWeight=[dict(policy=t[1], **t[2]) for t in trials])
        print(mode, rules[mode], report, flush=True)
    atomic_json(
        OUT / "operating-points.json",
        dict(results=comparison, policy=rules, calibrationIds=fit["calibrationIds"]),
    )
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            policy=rules,
            calibration=model.DIGEST(OUT / "operating-points.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("crops", "calibrate"))
    if p.parse_args().stage == "crops":
        jobs = [j for j in line.prep.fit.prev.fit.dev.batches() if j[0] == "calibration"]
        with ProcessPoolExecutor(4, initializer=line.prep.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, jobs))
    else:
        calibrate()
