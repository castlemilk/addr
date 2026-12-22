"""Fit channel support on whole training roofs, then select actions on separate calibration roofs."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_wing_channels as model
from ..scene_training import atomic_json
from . import fit_roof_shapes as prep
from . import roof_wing_channel_roster as roster
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching

OUT, WORK = roster.OUT, roster.WORK
MODES = ("aerial", "measured")
ACTIONS = ("add", "relabel", "withhold")


def path(job):
    a, t, i, _ = job
    return WORK / "development" / f"{a}-{t}-{i}.json.gz"


def packet(job):
    zone, t, idx, _ = job
    stamp = [
        model.DIGEST(model.geometry.__file__),
        model.DIGEST(model.__file__),
        model.DIGEST(model.previous.CARD),
        model.DIGEST(prep.source(job)),
    ]
    dst = path(job)
    if dst.exists() and saved(dst)["stamp"] == stamp:
        return
    original = {r["id"]: r for r in saved(prep.fit.prev.fit.dev.path(job))["rows"]}
    tile = prep.fit.prev.fit.roster.tile_surface(t)
    output = []
    for r in saved(prep.source(job)):
        if "aerial" not in r:
            continue
        orig = original[r["id"]]
        roof, g, _, height, ref = prep.fit.context(orig, tile)
        file = prep.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
        if model.DIGEST(file) != orig["image"]:
            raise ValueError("Training photo registration changed")
        out = dict(id=r["id"], split=zone, tile=t, g=g, ref={k: v.tolist() for k, v in ref.items()})
        with Image.open(file) as im:
            for mode, h in zip(MODES, (None, height), strict=True):
                old = model.previous.previous.revise(im, roof, g, r[mode], h)
                gr = prep.dev.compact(model.previous.revise(im, roof, g, old, h))
                actual, opts, x = model.observations(im, roof, g, gr, h)
                if actual != mode:
                    raise ValueError("Missing measured surface on training roof")
                pts = np.asarray([q["points"] for q in opts]).reshape(-1, 2, 2) * g
                match = {k: matching(v * g, pts) for k, v in ref.items()}
                y = np.column_stack(
                    (match["valley"].any(0), (match["ridge"].any(0) | match["hip"].any(0)))
                )
                out[mode] = dict(
                    x=np.round(x, 6).tolist(),
                    y=y.astype(int).tolist(),
                    rows=opts,
                    candidates=int(match["valley"].any(1).sum()),
                    marked=len(ref["valley"]),
                    graph=gr,
                )
        output.append(out)
    compressed(dst, dict(stamp=stamp, rows=output))
    print(zone, t, idx, len(output), flush=True)


def measure(r, graph):
    s = roster.base.trial.v45.measure({**r["ref"], "apex": None}, graph, r["g"], True)
    return np.array(
        [
            [s[k][m] for m in ("matched", "false", "coveredM", "full")]
            for k in ("ridge", "hip", "valley")
        ]
    )


def select(cal, mode, weights):
    cases = []
    for r in cal:
        b = r[mode]
        offers = (
            model.actions(b["rows"], model.previous.estimates(b["x"], weights)) if b["rows"] else []
        )
        base = measure(r, b["graph"])
        cases.append((r, b, offers, base, {}))

    def evaluate(policy):
        result = np.zeros((3, 4))
        acts = Counter()
        for r, b, options, current, cache in cases:
            active = tuple(
                (a, float(s), j)
                for a, s, j in options
                if policy.get(a) is not None and s >= policy[a]
            )
            if not active:
                continue
            key = tuple((a, j) for a, _, j in active)
            if key not in cache:
                new, changes = model.apply(b["graph"], b["rows"], active, policy, r["g"])
                cache[key] = (
                    (measure(r, new) - current, Counter(a for a, _ in changes))
                    if changes
                    else (np.zeros((3, 4)), Counter())
                )
            delta, used = cache[key]
            result += delta
            acts += used
        return result, acts

    def value(d):
        v = d[-1]
        all_ = d.sum(0)
        return (
            4 * v[0]
            - 2.5 * v[1]
            + 0.15 * v[2]
            + 0.6 * v[3]
            + 0.9 * all_[0]
            - 0.55 * all_[1]
            + 0.035 * all_[2]
        )

    trial = {}
    candidates = {}
    for a in ACTIONS:
        cuts = (
            np.r_[np.arange(0.10, 0.90, 0.05), 0.925, 0.95, 0.975, 0.99, 0.998]
            if a != "withhold"
            else np.r_[np.arange(0.60, 0.97, 0.025), 0.976, 0.985, 0.992, 0.997, 0.9995]
        )
        values = []
        for c in cuts:
            d, acts = evaluate({a: float(c)})
            values.append((float(c), float(value(d)), d.tolist(), sum(acts.values())))
        trial[a] = values
        # Keep a broad set of precise and high-recall thresholds for joint calibration.
        ranked = sorted((q for q in values if q[3] >= 2), key=lambda q: (q[1], q[0]), reverse=True)
        diverse = []
        for cut, _, delta, _ in ranked:
            if all(delta != old for _, old in diverse):
                diverse.append((cut, delta))
            if len(diverse) >= 4:
                break
        candidates[a] = [None, *[c for c, _ in diverse]]
    best = None
    for comb in product(*(candidates[a] for a in ACTIONS)):
        policy = dict(zip(ACTIONS, comb, strict=True))
        d, acts = evaluate(policy)
        v = d[-1]
        all_ = d.sum(0)
        # Release only policies which protect coverage and false positives together on calibration.
        if (
            v[0] < 0
            or v[1] > 0
            or v[2] < -0.001
            or v[3] < 0
            or all_[0] < 0
            or all_[1] > 0
            or all_[2] < -0.001
        ):
            continue
        rank = (value(d), -sum(acts.values()))
        if best is None or rank > best[0]:
            best = (rank, policy, d.tolist(), dict(acts))
    return dict(policy=best[1], delta=best[2], actions=best[3], trials=trial)


def train():
    jobs = prep.fit.prev.fit.dev.batches()
    packets = [saved(path(j)) for j in jobs]
    if any(
        p["stamp"][:3]
        != [
            model.DIGEST(model.geometry.__file__),
            model.DIGEST(model.__file__),
            model.DIGEST(model.previous.CARD),
        ]
        for p in packets
    ):
        raise ValueError("Mixed candidate code")
    rows = [r for p in packets for r in p["rows"]]
    tr = [r for r in rows if r["split"] in ("scorer", "scorer-west")]
    ca = [r for r in rows if r["split"] == "calibration"]
    split = json.loads((roster.prior.OUT / "training.json").read_bytes())
    if (
        len(rows) != len({r["id"] for r in rows})
        or set(split["trainingIds"]) != {r["id"] for r in tr}
        or set(split["calibrationIds"]) != {r["id"] for r in ca}
    ):
        raise ValueError("Development building split changed")
    all_weights = {}
    results = {}
    for mode in MODES:
        x = np.array([a for r in tr for a in r[mode]["x"]])
        y = np.array([b for r in tr for b in r[mode]["y"]])
        weights = np.array(
            [1 / np.sqrt(max(1, len(r[mode]["x"])) / 16) for r in tr for _ in r[mode]["x"]]
        )
        weights *= np.where(y[:, 0] > 0, 8, 1)
        forest = ExtraTreesRegressor(
            n_estimators=112,
            min_samples_leaf=4,
            max_features=0.75,
            max_depth=17,
            random_state=4801,
            n_jobs=3,
        )
        forest.fit(x, y, sample_weight=weights)
        tree = prep.arrays(forest)
        np.testing.assert_allclose(
            model.previous.estimates(x[::19], tree), forest.predict(x[::19]), atol=1e-8
        )
        all_weights.update({mode + "_" + k: v for k, v in tree.items()})
        results[mode] = dict(
            trainingProposals=len(y),
            positives=int(y[:, 0].sum()),
            calibrationReach=sum(r[mode]["candidates"] for r in ca),
            calibrationValleys=sum(r[mode]["marked"] for r in ca),
            **select(ca, mode, tree),
        )
        print(mode, {k: v for k, v in results[mode].items() if k != "trials"}, flush=True)
    save_arrays(model.WEIGHTS, **all_weights)
    fit = dict(
        trainingIds=sorted(r["id"] for r in tr),
        calibrationIds=sorted(r["id"] for r in ca),
        results=results,
        roles=["ridge", "hip", "valley"],
        metrics=["matched", "false", "coveredM", "full"],
    )
    atomic_json(OUT / "training.json", fit)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            training=model.DIGEST(OUT / "training.json"),
            policy={m: results[m]["policy"] for m in MODES},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=prep.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, prep.fit.prev.fit.dev.batches()))
    else:
        train()
