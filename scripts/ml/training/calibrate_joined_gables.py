"""Select a release on validation buildings and guard the photographed chimney and flat step."""

from itertools import product

import numpy as np
import torch
from PIL import Image

from . import learn_joined_gables as train

model, data, cases, old, OUT = train.model, train.data, train.cases, train.old, train.OUT


def summarize(r, paths):
    s = cases.measure(r["truth"], [q[1].tolist() for q in paths])
    hits = len(s["matches"])
    return np.array(
        [
            len(r["truth"]) - hits,
            len(paths) - hits,
            s["coveredM"],
            s["unsupportedM"],
            len(s["whole"]),
        ]
    )


def controls():
    examples = []
    for chimney in (True, False):
        folder = model.geo.base.OUT if chimney else model.geo.OUT
        item = old.read(
            folder / ("chimney-blind-input.json" if chimney else "height-step-input.json")
        )
        shape = cases.prior.footprint(item["eave"])
        g = item["metresPerPixel"]
        target = (
            np.asarray(old.read(folder / "chimney-check.json")["farSide"][0]["mark"]) * g
            if chimney
            else None
        )
        with Image.open(
            folder / ("chimney-native.png" if chimney else "height-step-original.png")
        ) as im:
            lines = (
                model.geo.base.trace(im, shape, g, item["lines"])[0]
                if chimney
                else item["independentSourceRidges"]
            )
            for neighbour in item["adjoiningRoofs"]:
                pool = model.enumerate_paths(im, shape, g, lines, neighbour)
                if pool is not None:
                    comparison = model.compare(pool, model.score(pool.x))
                    good = (
                        np.linalg.norm(pool.paths[:, 1] - target, axis=2).max(1) < 0.50
                        if target is not None
                        else np.zeros(len(pool.x), bool)
                    )
                    examples.append((pool, comparison, good))
    return examples


def panels(splits):
    out = []
    baseline = np.zeros(5)
    for name in splits:
        meta, ds = train.packed(name)
        mode = "single" if name == "single-dev" else "dual"
        form_rows = old.read(
            data.WORK / (("dev" if name == "single-dev" else name) + "-forms.json")
        )
        forms = {tuple(sorted((p["source"], p["peer"]))): p[mode] for p in form_rows}
        v = np.concatenate(
            [model.score(batch) for batch in np.array_split(ds["x"], max(1, len(ds["x"]) // 8000))]
        )
        i = 0
        for r in meta:
            n = i + r["n"]
            paths = ds["paths"][i:n]
            base = summarize(r, paths[ds["prior"][i:n]])
            baseline += base
            if n == i:
                pool = order = None
            else:
                pool = model.Pool(
                    paths,
                    ds["x"][i:n],
                    ds["prior"][i:n],
                    0,
                    forms[tuple(sorted((r["source"], r["peer"])))],
                )
                order = model.compare(pool, v[i:n])
            out.append((r, pool, order, {}))
            i = n
    return out, baseline


def calibration(splits, checks):
    cases_, baseline = panels(splits)
    tested = []
    for gate, cost, margin, relative, penalty in product(
        (0.31, 0.39, 0.47, 0.55, 0.63, 0.71, 0.80, 0.88),
        (0.14, 0.48),
        (0.02, 0.14),
        (0.0, 0.9, 2.4),
        (0.24, 0.60),
    ):
        policy = dict(
            gate=gate,
            cost=cost,
            margin=margin,
            replaceGate=0.24,
            minimum=0.18,
            relative=relative,
            flatPenalty=penalty,
        )
        if any(
            (good.any() and (len(chosen) != 1 or not good[chosen[0][0]]))
            or (not good.any() and bool(chosen))
            for p, belief, good in checks
            for chosen in [model.decide(p, belief, policy)]
        ):
            continue
        total = np.zeros(5)
        for r, p, belief, memo in cases_:
            ids = (
                tuple(sorted(j for j, _ in model.decide(p, belief, policy)))
                if p is not None
                else ()
            )
            if ids not in memo:
                memo[ids] = summarize(r, p.paths[list(ids)] if ids else [])
            total += memo[ids]
        tested.append((total, policy))
    if not tested:
        raise ValueError("No policy passed the known chimney and roof step controls")

    def utility(m):
        misses, false, length, extra, full = m[0]
        return -1.4 * misses - 2.2 * false + 0.045 * length - 0.09 * extra + 0.45 * full

    improved = [
        v
        for v in tested
        if v[0][0] < baseline[0] and v[0][2] > baseline[2] and v[0][4] >= baseline[4]
    ]
    budget = [v for v in improved if v[0][1] <= baseline[1] and v[0][3] <= baseline[3]]
    best, policy = max(budget or improved or tested, key=utility)
    return policy, dict(
        pairs=len(cases_) // 2,
        before=baseline.tolist(),
        after=best.tolist(),
        withinBudget=bool(budget),
        policiesPassingControls=len(tested),
    )


def run():
    torch.set_num_threads(1)
    checks = controls()
    card = dict(headsSha256=data.sha(OUT / "heads.json"), parent=data.PARENT.name)
    for name, splits in (("dual", ("dev", "prior-dev")), ("single", ("single-dev",))):
        card[name], card[name + "Validation"] = calibration(splits, checks)
        print(name, card[name + "Validation"], card[name], flush=True)
    old.corpus.save(OUT / "policy.json", card)


if __name__ == "__main__":
    run()
