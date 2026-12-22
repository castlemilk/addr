"""Set photographed-end correction and rejection thresholds using untouched validation buildings."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image

from .. import hipped_crest_path as expert
from . import calibrate_joined_gables as calibration
from . import learn_joined_gables as fit

model, data, cases, old = fit.model, fit.data, fit.cases, fit.old


def jobs(splits, mode, basecard):
    rows = []
    for s in splits:
        source = cases.records("dev") if s == "prior-dev" else data.records("dev")
        meta, ds = fit.packed(s)
        forms = old.read(data.WORK / (("dev" if s == "single-dev" else s) + "-forms.json"))
        lookup = {tuple(sorted([p["source"], p["peer"]])): p[mode] for p in forms}
        i = 0
        for t, r in enumerate(meta):
            n = i + r["n"]
            input_ = source[t // 2]
            if t % 2:
                input_ = fit.old_fit.reverse(input_)
            if (input_["source"], input_["peer"]) != (r["source"], r["peer"]):
                raise ValueError("Validation order changed")
            proposed = []
            before = ds["paths"][i:n][ds["prior"][i:n]]
            if n > i:
                pack = model.Pool(
                    ds["paths"][i:n],
                    ds["x"][i:n],
                    ds["prior"][i:n],
                    0,
                    lookup[tuple(sorted([r["source"], r["peer"]]))],
                )
                chosen = model.shortlist(
                    pack, model.compare(pack, model.score(pack.x)), basecard[mode]
                )
                proposed = [
                    (pack.paths[j], None if anchor is None else pack.paths[anchor], reserve)
                    for j, anchor, reserve in chosen
                ]
            rows.append((input_, r["truth"], before, proposed))
            i = n
    return rows


def inspect(job):
    cv2.setNumThreads(1)
    r, truth, before, proposals = job
    results = []
    if proposals:
        ctx = expert.prepare(
            cases.image(r),
            *[cases.prior.footprint(r[k]) for k in ("sourceEave", "peerEave")],
            r["g"],
        )
        for path, anchor, reserve in proposals:
            new, score, gain = expert.proposal(ctx, path)
            results.append(
                [
                    path.tolist(),
                    anchor.tolist() if anchor is not None else None,
                    [new.tolist(), score, gain],
                    reserve,
                ]
            )
    return dict(
        source=r["source"], peer=r["peer"], truth=truth, before=before.tolist(), options=results
    )


def controls(mode, basecard):
    result = []
    for chimney in (True, False):
        folder = model.geo.base.OUT if chimney else model.geo.OUT
        item = old.read(
            folder / ("chimney-blind-input.json" if chimney else "height-step-input.json")
        )
        hw = cases.prior.footprint(item["eave"])
        g = item["metresPerPixel"]
        check = (
            np.asarray(old.read(folder / "chimney-check.json")["farSide"][0]["mark"]) * g
            if chimney
            else None
        )
        with Image.open(
            folder / ("chimney-native.png" if chimney else "height-step-original.png")
        ) as im:
            initial = (
                model.geo.base.trace(im, hw, g, item["lines"])[0]
                if chimney
                else item["independentSourceRidges"]
            )
            for nb in item["adjoiningRoofs"]:
                pack = model.enumerate_paths(im, hw, g, initial, nb)
                if pack is None:
                    continue
                picks = model.shortlist(
                    pack, model.compare(pack, model.score(pack.x)), basecard[mode]
                )
                ctx = expert.prepare(im, hw, cases.prior.footprint(nb["eave"]), g)
                options = [
                    (
                        pack.paths[j],
                        pack.paths[i] if i is not None else None,
                        expert.proposal(ctx, pack.paths[j]),
                        is_reserve,
                    )
                    for j, i, is_reserve in picks
                ]
                result.append((options, check))
    return result


def choose(rows, checks):
    def measure(truth, paths):
        return calibration.summarize(dict(truth=truth), [np.asarray(z) for z in paths])

    cache = [{} for _ in rows]
    base = sum(measure(r["truth"], r["before"]) for r in rows)
    tested = []
    for new, station, gain, restore, reserve in product(
        (0.0, 0.25, 0.42, 0.58, 0.76),
        (0.20, 0.42, 0.65),
        (0.02, 0.075, 0.16),
        (0.0, 0.35),
        (0.42, 0.53, 0.64, 0.76, 0.88, 1.01),
    ):
        p = dict(newJoin=new, placement=station, gain=gain, restore=restore, reserve=reserve)
        safe = True
        for opts, guard in checks:
            paths = [
                v for a, b, c, res in opts if (v := expert.resolve(a, b, c, p, res)) is not None
            ]
            if (guard is None and paths) or (
                guard is not None
                and (
                    len(paths) != 1
                    or np.max(np.linalg.norm(np.array(paths[0][1]) - guard, axis=1)) >= 0.50
                )
            ):
                safe = False
                break
        if not safe:
            continue
        total = np.zeros(5)
        for record, stored in zip(rows, cache, strict=True):
            paths = []
            ids = []
            for a, b, c, res in record["options"]:
                path = expert.resolve(a, b, c, p, res)
                ids.append(0 if path is None else 1 if path is a else 2 if path is b else 3)
                if path is not None:
                    paths.append(np.asarray(path))
            key = tuple(ids)
            if key not in stored:
                stored[key] = measure(record["truth"], paths)
            total += stored[key]
        tested.append((total, p))
    if not tested:
        raise ValueError("No operating point preserved the chimney and flat-step controls")
    feasible = [
        q
        for q in tested
        if q[0][0] < base[0]
        and q[0][1] <= base[1]
        and q[0][2] > base[2]
        and q[0][3] < base[3]
        and q[0][4] >= base[4]
    ]

    def value(q):
        m = q[0]
        return -1.4 * m[0] - 2.8 * m[1] + 0.06 * m[2] - 0.12 * m[3] + 0.55 * m[4]

    best, policy = max(feasible or tested, key=value)
    return dict(
        policy=policy,
        before=base.tolist(),
        after=best.tolist(),
        withinBudget=bool(feasible),
        validationPairs=len(rows) // 2,
    )


def run():
    torch.set_num_threads(1)
    basecard = old.read(data.OUT / "policy.json")
    result = dict(
        ends=data.sha(data.OUT / "hip-ends.npz"), policy=data.sha(data.OUT / "policy.json")
    )
    for mode, splits in (("dual", ("dev", "prior-dev")), ("single", ("single-dev",))):
        jobs_ = jobs(splits, mode, basecard)
        with ProcessPoolExecutor(5) as pool:
            rows = list(pool.map(inspect, jobs_, chunksize=4))
        old.corpus.save(data.WORK / (mode + "-hip-development.json"), rows)
        result[mode] = choose(rows, controls(mode, basecard))
        print(mode, result[mode], flush=True)
    old.corpus.save(data.OUT / "hip-policy.json", result)


if __name__ == "__main__":
    run()
