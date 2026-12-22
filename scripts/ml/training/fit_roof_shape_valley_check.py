"""Learn measured valley support and choose its operating points on independent calibration roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_shape_valley_check as model
from ..scene_training import atomic_json
from . import fit_roof_shapes as prep
from . import roof_shape_valley_roster as roster
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching

OUT, WORK = roster.OUT, roster.WORK


def measures(graph, ref, g):
    scores = roster.previous.trial.v45.measure({**ref, "apex": None}, graph, g, True)
    return np.array(
        [
            [scores[k][m] for m in ("matched", "false", "coveredM", "full")]
            for k in ("ridge", "hip", "valley")
        ]
    )


def packet(job):
    a, t, i, _ = job
    tile = prep.fit.prev.fit.roster.tile_surface(t)
    originals = {r["id"]: r for r in saved(prep.fit.prev.fit.dev.path(job))["rows"]}
    rows = []
    for r in saved(prep.source(job)):
        if "measured" not in r:
            continue
        roof, g, _, h, ref = prep.fit.context(originals[r["id"]], tile)
        with Image.open(prep.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")) as im:
            b = model.previous.previous.revise(im, roof, g, r["measured"], h)
            n = model.previous.revise(im, roof, g, b, h)
            changes = model.changes(b, n, g)
            obs = model.Evidence(im, roof, g, h)
            if obs.profile.height is None:
                raise ValueError("Missing registered heights")
            if a == "calibration":
                paths = [q["points"] for _, q in changes]
                feat = model.path_features(obs, paths)
                rows.append(
                    dict(
                        id=r["id"],
                        split="cal",
                        g=g,
                        x=feat.tolist() if feat is not None else [],
                        choices=[[source, q["id"]] for source, q in changes],
                        ref=r["ref"],
                        base=measures(b, ref, g).tolist(),
                        new=measures(n, ref, g).tolist(),
                        graph=prep.dev.compact(n),
                    )
                )
                continue
            paths = [q["points"] for gr in (b, n) for q in gr["lines"] if q["kind"] == "valley"]
            count = len(paths)
            for v in ref["valley"]:
                if np.linalg.norm(np.diff(v, axis=0)) * g < 0.5:
                    continue
                u = v[1] - v[0]
                off = u[::-1] * [-1, 1] / np.linalg.norm(u) / g
                paths.extend([v, v + 0.18 * off, v + 0.89 * off, v - 0.92 * off])
            paths.extend([*ref["ridge"][:6], *ref["hip"][:6]])
            if not paths:
                rows.append(dict(id=r["id"], split="train", x=[], y=[], w=[]))
                continue
            ps = np.asarray(paths)
            y = matching(ref["valley"] * g, ps * g).any(0)
            x = model.path_features(obs, ps)
            rows.append(
                dict(
                    id=r["id"],
                    split="train",
                    x=x.tolist(),
                    y=y.astype(float).tolist(),
                    w=[2.0] * count + [1.0] * (len(paths) - count),
                )
            )
    compressed(WORK / "training" / f"{a}-{t}-{i}.json.gz", rows)


def train():
    rows = [
        r
        for j in prep.fit.prev.fit.dev.batches()
        for r in saved(WORK / "training" / f"{j[0]}-{j[1]}-{j[2]}.json.gz")
    ]
    tr = [r for r in rows if r["split"] == "train"]
    cal = [r for r in rows if r["split"] == "cal"]
    ids = {r["id"] for r in rows}
    fresh = {r["id"] for rs in saved(OUT / "footprints.json.gz").values() for r in rs}
    if (
        len(rows) != len(ids)
        or ids & fresh
        or ids & {r["id"] for r in saved(prep.OUT / "drawings.json.gz")}
    ):
        raise ValueError("Evaluation roof reused in fitting")
    x = np.array([v for r in tr for v in r["x"]])
    y = np.array([v for r in tr for v in r["y"]])
    w = np.array([v / max(1, np.sqrt(len(r["w"]))) for r in tr for v in r["w"]])
    forest = ExtraTreesRegressor(
        n_estimators=96,
        max_depth=13,
        min_samples_leaf=3,
        max_features=0.78,
        n_jobs=2,
        random_state=4781,
    )
    forest.fit(x, y, sample_weight=w)
    head = prep.arrays(forest)
    np.testing.assert_allclose(
        model.previous.estimates(x[::29], head)[:, 0], forest.predict(x[::29]), atol=1e-8
    )
    save_arrays(model.WEIGHTS, **head)
    original = np.sum([np.array(r["new"]) - r["base"] for r in cal], axis=0)
    cases = []
    for r in cal:
        if r["x"]:
            s = model.previous.estimates(r["x"], head)[:, 0]
            cases.append((r, [[*q, v] for q, v in zip(r["choices"], s, strict=True)]))
    best = None
    cache = {}
    for protect, require in product(
        (0.06, 0.14, 0.22, 0.32, 0.44, 0.58, 0.72, 0.87, 1.01),
        (0.0, 0.06, 0.12, 0.20, 0.30, 0.42, 0.56, 0.72),
    ):
        policy = dict(protect=protect, require=require)
        delta = original.copy()
        changed = 0
        for r, obs in cases:
            keep, remove = model.decision(obs, policy)
            if keep:
                delta += np.subtract(r["base"], r["new"])
                changed += 1
            elif remove:
                key = r["id"], tuple(sorted(remove))
                if key not in cache:
                    gr = {
                        **r["graph"],
                        "lines": [q for q in r["graph"]["lines"] if q["id"] not in remove],
                    }
                    cache[key] = measures(gr, r["ref"], r["g"]) - r["new"]
                delta += cache[key]
                changed += 1
        v = delta[-1]
        overall = delta.sum(0)
        base = original.sum(0)
        # Fix missed and false valleys separately, preserving the majority of the all-line improvement.
        safe = overall[0] >= 0.75 * base[0] and overall[2] >= 0.78 * base[2] and overall[1] <= 0
        valley_ok = v[0] >= 0 and v[1] <= 0 and v[2] >= 0 and v[3] >= 0
        obj = (
            bool(safe),
            bool(valley_ok),
            3 * v[0] - 1.7 * v[1] + 0.22 * v[2] + 0.55 * v[3] + 0.06 * prep.model.merit(overall),
            -changed,
        )
        if best is None or obj > best[0]:
            best = obj, policy, delta.tolist(), changed
    atomic_json(
        OUT / "training.json",
        dict(
            trainingIds=sorted(r["id"] for r in tr),
            calibrationIds=sorted(r["id"] for r in cal),
            examples=len(x),
            policy=best[1],
            roles=["ridge", "hip", "valley"],
            metrics=prep.METRICS,
            rawDelta=original.tolist(),
            refinedDelta=best[2],
            changed=best[3],
        ),
    )
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            policy=best[1],
            training=model.DIGEST(OUT / "training.json"),
        ),
    )
    print("Selected", best[1], best[3], best[2], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=prep.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, prep.fit.prev.fit.dev.batches()))
    else:
        train()
