"""Apply and score a separate optional safety check without changing the original trial."""

import sys
from pathlib import Path

import numpy as np
from shapely import Polygon

from . import judge_eave_shadow_join as judge
from . import paired_eave_shadow_join as paired
from .collect_eave_shadow_join import OUT, WORK, archive, digest, read, save

first = paired.first
OUTPUT = WORK / "second-pass.json"
LOCK = OUT / "challenge-lock.json"
REPORT = OUT / "challenge.json"
PIN = "9346a3f2f062c28c4de194a410186bf4c2bc9f86566f7fabe0c482220e79edc0"


def pair(r, rgb, head, t):
    """Sample the candidate directed towards the outside of the smaller outline."""
    if not r.get("evidence", {}).get("correct"):
        return dict(**r, second="unnecessary")
    p, q = Polygon(r["before"]), Polygon(r["after"])
    a, b = first.decision.ccw(p), first.decision.ccw(q)
    moved = first.decision.mag(a[:, None] - b).min(axis=1) * r["g"] > 0.02
    if moved.sum() != 2:
        raise ValueError("Expected one shifted edge")
    i = np.flatnonzero(moved & np.roll(moved, -1))
    if len(i) != 1:
        raise ValueError("Broken edge")
    line = a[(i[0] + np.arange(2)) % len(a)]
    off = np.asarray(r["evidence"]["offset"]) / r["g"]
    pts, v = paired.photo.rays(line[None], r["g"])
    target = line[None] - v[:, None, :] * r["evidence"]["delta"]
    if np.max(first.decision.mag(target[0, :, None] - b).min(axis=1)) * r["g"] > 0.002:
        raise ValueError("Direction changed")
    val = paired.features(rgb, line[None] + off, target + off, r["g"])
    prob = float(paired.expit(paired.photo.logits(val, head))[0])
    return dict(**r, second="allow" if prob >= t else "hold", confidence=prob)


def signatures():
    return {
        str(p): digest(p)
        for p in [first.LOCK, paired.SPEC, paired.WEIGHTS, judge.REPORT, OUTPUT, Path(__file__)]
    } | paired.source()


def predict():
    first.verify()
    if digest(judge.REPORT) != PIN:
        raise ValueError("Different trial")
    head, t = paired.load()
    records = {}
    local = []
    for (r, _, _, rgb), v in zip(first.bound_inputs(), read(first.LOCAL), strict=True):
        if r["code"] != v["code"]:
            raise ValueError("Local mismatch")
        local.append(pair(v, rgb, head, t))
    records["local"] = local
    for k in ("additional", "holdout", "replica"):
        current = []
        for x in first.old.source(k):
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
            group = first.stress(x, p)
            if not group:
                continue
            rgb = np.asarray(archive.bank.image(x))
            current.extend([pair(r, rgb, head, t) for r in group])
        records[k] = current
        print(k, len(current), flush=True)
    if [
        {k: v for k, v in r.items() if k not in ("second", "confidence")}
        for r in records["additional"]
    ] != read(first.STRESS):
        raise ValueError("Previous challenge changed")
    save(OUTPUT, records)
    save(LOCK, signatures())


def apply(r):
    return dict(r, after=r["before"], route="hold") if r["second"] == "hold" else r


def score():
    first.verify()
    if signatures() != read(LOCK):
        raise ValueError("Invalid second pass")
    records = read(OUTPUT)
    local = []
    for r, (_, truth, meta) in zip(
        records["local"], archive.prior.score.local_targets(), strict=True
    ):
        if meta["code"] != r["code"]:
            raise ValueError("Wrong case")
        local.append(dict(**judge.prior.local(apply(r), truth), group=meta["group"]))
    metrics = {
        g: judge.prior.batch([k for k in local if k["group"] == g])
        for g in ("edited", "accepted")
    }
    decisions = {
        r["code"]: dict(outcome=r["second"], value=r["confidence"])
        for r in records["local"]
        if "confidence" in r
    }
    trials = {}
    for name in ("additional", "holdout", "replica"):
        rows = records[name]
        results = []
        for intact, harmed in zip(rows[::2], rows[1::2], strict=True):
            if (
                intact["code"] != harmed["code"]
                or intact["kind"] != "intact"
                or harmed["kind"] != "simulated"
            ):
                raise ValueError("Unpaired test")
            truth = Polygon(intact["before"])
            for row in (intact, harmed):
                trial = judge.prior.local(row, truth)
                second = judge.prior.local(apply(row), truth)
                second["values"]["trial"] = trial["values"]["after"]
                results.append(dict(**second, kind=row["kind"]))
        trials[name] = {
            kind: judge.prior.batch([r for r in results if r["kind"] == kind])
            for kind in ("intact", "simulated")
        }
        print(
            name,
            [
                (r["trial"]["misses"], r["after"]["misses"], r["after"]["falseCut"])
                for r in trials[name].values()
            ],
        )
    save(REPORT, dict(lock=digest(LOCK), summary=trials, local=metrics, decisions=decisions))
    print(decisions)


if __name__ == "__main__":
    if sys.argv[1:] == ["--score"]:
        score()
    else:
        predict()
