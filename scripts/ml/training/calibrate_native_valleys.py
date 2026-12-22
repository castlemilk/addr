"""Select a native-image release policy by replaying automatic geometry on calibration roofs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import native_valley_model as model
from ..scene_training import atomic_json
from . import fit_aerial_valleys as old
from . import native_valley_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
FAMILIES = ("native", "junction", "eave", "existing role")


def calibrations():
    return [j for j in old.PARTS() if j[0] == "calibration"]


def cases(job):
    rows = saved(old.path(job))["rows"]
    out = []
    for r in rows:
        roof = Polygon(r["ring"], r["holes"])
        with Image.open(old.PHOTO / (r["id"] + ".png")) as im:
            cand, form, weak, native, prior = model.prepare(im, roof, r["g"], r["graph"])
        out.append(
            {
                **{
                    k: r[k]
                    for k in ("id", "g", "ring", "holes", "graph", "simple", "ref", "crests")
                },
                "rows": cand,
                "form": form.tolist(),
                "weak": weak,
                "native": native.tolist(),
                "prior": prior.tolist(),
            }
        )
    compressed(
        cache(job), dict(signature=model.signature(), source=model.DIGEST(old.path(job)), rows=out)
    )
    print(job[:3], len(out), flush=True)


def cache(job):
    return WORK / f"calibration-{job[1]}-{job[2]}.gz"


def load():
    result = []
    for job in calibrations():
        data = saved(cache(job))
        if data["signature"] != model.signature() or data["source"] != model.DIGEST(old.path(job)):
            raise ValueError("Stale calibration rows")
        result.extend(data["rows"])
    cal = json.loads((old.OUT / "training.json").read_bytes())["calibrationIds"]
    if set(cal) != {r["id"] for r in result} or len(cal) != len(result):
        raise ValueError("Incomplete calibration")
    return result


def args(r):
    return (
        r["rows"],
        np.array(r["form"]),
        r["weak"],
        np.array(r["native"]).reshape(-1, 3),
        np.array(r["prior"]),
    )


def choose_removal(rows):
    cache = {}
    starts = [old.metrics(r, r["graph"]) for r in rows]
    best = None
    for retain, simple in product((0.18, 0.4, 0.65, 0.85, 1.01), (0.28, 0.52, 0.75, 0.90, 1.01)):
        policy = dict(retain=retain, simpleRemove=simple)
        totals = np.zeros(6)
        for r, b in zip(rows, starts, strict=True):
            cand, form, weak, native, _ = args(r)
            g, act = model.remove(r["graph"], cand, form, weak, native, policy)
            if not act:
                continue
            key = (r["id"], tuple(v["lineId"] for v in act))
            if key not in cache:
                cache[key] = old.metrics(r, g) - b
            totals += cache[key]
        if totals[0] < 0 or totals[3] < 0:
            continue
        rank = (-totals[4], -totals[1] + 0.55 * totals[2], totals[2], simple, -retain)
        if best is None or rank > best[0]:
            best = rank, policy, totals
    return best[1], best[2]


def feasible(job):
    r, policy = job
    cand, form, weak, native, prior = args(r)
    g = r["g"]
    roof = Polygon(r["ring"], r["holes"])
    graph, _ = model.remove(r["graph"], cand, form, weak, native, policy)
    before = old.metrics(r, graph)
    known = set()
    for k, ss in r["crests"].items():
        ps = [q for q in graph["lines"] if q["kind"] == k]
        refs = (np.asarray(ss).reshape(-1, 2, 2) * g).tolist()
        loc = (np.asarray([q["points"] for q in ps]).reshape(-1, 2, 2) * g).tolist()
        known.update(ps[j]["id"] for _, j in old.spans.line_match_pairs(refs, loc))
    found = {}
    scores = model.ranks(cand, native, prior, form)
    for i in np.argsort(-scores, kind="stable"):
        q = cand[i]
        f = model.group(q)
        if q["uid"] or f in found:
            continue
        trial = model.base.geometry.attach(graph, q, roof, g, scores[i])
        if trial is None or not model.base.previous.previous.valid(trial, roof, g):
            continue
        found[f] = [
            float(scores[i]),
            [*list(old.metrics(r, trial) - before), int(q.get("change") in known)],
        ]
        if len(found) == 4:
            break
    return found


def fit():
    rows = load()
    n = len(rows)
    remove, initial = choose_removal(rows)
    print("Removals", remove, initial.tolist(), flush=True)
    with ProcessPoolExecutor(5, initializer=old.roster.base.data.init) as w:
        obs = list(w.map(feasible, [(r, remove) for r in rows], chunksize=4))
    scores = np.full((n, 4), -1.0)
    effects = np.zeros((n, 4, 7))
    for i, found in enumerate(obs):
        for j, f in enumerate(FAMILIES):
            if f in found:
                scores[i, j], effects[i, j] = found[f]
    ix = np.arange(n)
    simple = np.array([r["form"][1] for r in rows])
    best = None
    # A compact set of operating points limits selection on scarce positives.
    levels = (0.045, 0.08, 0.13, 0.20, 0.30, 0.45, 0.64, 2.0)
    for cutoff, any_min in product((0.035, 0.10, 0.35, 1.01), (0.0, 0.35, 0.62, 0.78, 0.90)):
        use = np.where(
            (simple[:, None] <= cutoff)
            & (np.array([r["form"][0] for r in rows])[:, None] >= any_min),
            scores,
            -1,
        )
        for cuts in product(levels, repeat=4):
            eligible = np.where(use >= cuts, use, -1)
            win = eligible.argmax(1)
            ok = eligible[ix, win] >= 0
            change = np.r_[initial, 0] + effects[ix[ok], win[ok]].sum(0)
            # The research setting prioritises drawing missing valleys. On calibration it
            # cannot add false lines to simple roofs or sacrifice a matched crest. Allow
            # up to two extra complex-roof false lines per additional marked valley.
            if (
                change[0] < 0
                or change[3] < 0
                or change[4] > 0
                or change[6] > 0
                or change[1] > 2 * change[0]
            ):
                continue
            key = (
                change[0],
                change[3],
                -change[4],
                -change[1],
                round(change[2], 1),
                sum(c == 2 for c in cuts),
                min(cuts),
                -cutoff,
            )
            if best is None or key > best[0]:
                best = (
                    key,
                    {
                        **remove,
                        "simpleMax": cutoff,
                        "anyMin": any_min,
                        "cuts": dict(zip(FAMILIES, cuts, strict=True)),
                    },
                    change[:6],
                )
    if best is None:
        raise ValueError("No admissible calibration policy")
    _, policy, change = best
    observed = np.zeros(6)
    for r in rows:
        out, act = model.decode(
            Polygon(r["ring"], r["holes"]), r["g"], r["graph"], *args(r), policy
        )
        if act:
            observed += old.metrics(r, out) - old.metrics(r, r["graph"])
    np.testing.assert_allclose(observed, change, atol=1e-7)
    print("Policy", policy, "delta", change.tolist(), flush=True)
    atomic_json(
        OUT / "calibration.json",
        dict(
            ids=[r["id"] for r in rows],
            policy=policy,
            delta=change.tolist(),
            initial=initial.tolist(),
            achievable=obs,
            metrics=["matched", "false", "coveredM", "full", "falseOnSimple", "missed"],
        ),
    )
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            policy=policy,
            fit=model.DIGEST(OUT / "training.json"),
            calibration=model.DIGEST(OUT / "calibration.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "fit"))
    if p.parse_args().stage == "prepare":
        with ProcessPoolExecutor(5, initializer=old.roster.base.data.init) as w:
            list(w.map(cases, calibrations()))
    else:
        fit()
