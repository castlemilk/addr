"""Learn individual, drawable pitch-network valleys from surveyed buildings and calibrate their release."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import connected_pitch_branches as branches
from .. import connected_pitch_model as model
from ..scene_training import atomic_json
from . import fit_connected_pitches as whole
from . import fit_native_valley_ranker as extra
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching

geo, dev = whole.roster, whole.dev
WEIGHTS = model.BRANCH_WEIGHTS


def extra_buildings():
    training = set(json.loads((dev.OUT / "slope-training.json").read_bytes())["trainingIds"])
    training -= set(json.loads((dev.OUT / "training.json").read_bytes())["trainingIds"])
    bins = [[], []]
    for t in sorted(extra.slopes.sources()):
        with np.load(extra.slopes.WORK / (t + ".npz"), allow_pickle=False) as z:
            for uid, n in zip(z["ids"].tolist(), z["marks"], strict=True):
                if uid in training:
                    bins[int(n > 0)].append((uid, t))
    groups = {}
    for rows, cap in zip(bins, (140, 320), strict=True):
        for uid, t in sorted(
            rows, key=lambda x: hashlib.sha256(("connected-pitch/" + x[0]).encode()).digest()
        )[:cap]:
            groups.setdefault(t, set()).add(uid)
    return groups


def jobs():
    return [(j, None) for j in dev.PARTS()] + [
        (("extra", t, 0), ids) for t, ids in sorted(extra_buildings().items())
    ]


def path(job):
    return geo.WORK / ("branches-" + "-".join(map(str, job[:3])) + ".gz")


def record(uid, image, roof, g, graph, refs):
    opts = model.options(image, roof, g, graph)
    rows = branches.branches(image, roof, g, graph, opts)
    stats = whole.measures(graph, refs, g)
    refs_m = np.asarray(refs["valley"]).reshape(-1, 2, 2) * g
    other = np.asarray(refs["ridge"] + refs["hip"]).reshape(-1, 2, 2) * g
    marks = []
    for spec, x, changed in rows:
        pts = np.asarray(spec["points"])[None] * g
        delta = whole.measures(changed, refs, g) - stats
        hit = np.flatnonzero(matching(refs_m, pts)[:, 0])
        endpoint = max(
            [
                0.0,
                *(
                    np.exp(
                        -0.5
                        * (
                            min(
                                np.linalg.norm(refs_m[j] - p, axis=1).max()
                                for p in (pts[0], pts[0, ::-1])
                            )
                            / 0.8
                        )
                        ** 2
                    )
                    for j in hit
                ),
            ]
        )
        marks.append(
            dict(
                x=x.tolist(),
                y=[int(delta[0] > 0), float(endpoint), int(matching(other, pts).any())],
                delta=delta.tolist(),
            )
        )
    return dict(
        id=uid,
        branches=marks,
        simple=not len(refs_m) and not refs["hip"] and len(refs["ridge"]) <= 1,
    )


def packet(args):
    job, ids = args
    tag, t, _ = job[:3]
    out = []
    if tag == "extra":
        folder, spec = extra.slopes.sources()[t]
        for uid, im, roof, g, shift, tri in extra.registered_roofs(folder, t, spec):
            if uid not in ids:
                continue
            refs = extra.swiss_lines(tri, g, shift)
            if all(model.geometry.connected_layout(roof, g, tol) is None for tol in (0.07, 0.34)):
                out.append(
                    dict(
                        id=uid,
                        branches=[],
                        simple=not refs["valley"] and not refs["hip"] and len(refs["ridge"]) <= 1,
                    )
                )
                continue
            out.append(
                record(uid, im, roof, g, model.previous.base.previous.predict(im, roof, g), refs)
            )
        if {r["id"] for r in out} != ids:
            raise ValueError("Missing development roofs")
    else:
        rows = saved(whole.native.cache(job) if tag == "calibration" else dev.path(job))["rows"]
        for r in rows:
            roof = Polygon(r["ring"], r["holes"])
            graph = r["graph"]
            if tag == "calibration":
                graph, _ = model.previous.decode(
                    roof,
                    r["g"],
                    graph,
                    *whole.native.args(r),
                    model.previous.registered()["policy"],
                )
            with Image.open(dev.PHOTO / (r["id"] + ".png")) as im:
                out.append(
                    record(r["id"], im, roof, r["g"], graph, {"valley": r["ref"], **r["crests"]})
                )
    compressed(path(job), out)
    print(tag, t, len(out), sum(len(r["branches"]) for r in out), flush=True)


def fit():
    tr, cal = [], []
    for job, _ in jobs():
        (cal if job[0] == "calibration" else tr).extend(saved(path(job)))
    ids, valid = [r["id"] for r in tr], [r["id"] for r in cal]
    held = {r["id"] for r in saved(geo.previous.OUT / "drawings.json.gz")}
    held.update(r["id"] for rs in saved(geo.OUT / "footprints.json.gz").values() for r in rs)
    if len(set(ids + valid)) != len(ids + valid) or held.intersection(ids + valid):
        raise ValueError("Overlapping physical buildings")
    rows = [q for r in tr for q in r["branches"]]
    x = np.array([q["x"] for q in rows])
    y = np.array([q["y"] for q in rows])
    sample_weight = np.where(y[:, 0] > 0, 5.0, 1.0)
    model_fit = ExtraTreesRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=2,
        max_features=0.82,
        n_jobs=3,
        random_state=5064,
    )
    model_fit.fit(x, y, sample_weight=sample_weight)
    weights = dev.old.prep.arrays(model_fit)
    np.testing.assert_allclose(
        model.estimates(x[::16], weights), model_fit.predict(x[::16]), atol=1e-7
    )
    save_arrays(WEIGHTS, **weights)
    whole_card = json.loads((geo.OUT / "training.json").read_bytes())
    full = model.head(model.DIGEST(model.WEIGHTS))
    skip = set()
    for job in whole.native.calibrations():
        for r in saved(whole.file(job))["rows"]:
            qs = r["candidates"]
            if (
                qs
                and max(model.release_value(model.estimates([q["x"] for q in qs], full)))
                >= whole_card["policy"]["minScore"]
            ) or any(r["duplicate"]):
                skip.add(r["id"])
    score, delta, simple = [], [], []
    for r in cal:
        qs = r["branches"]
        if not qs or r["id"] in skip:
            continue
        preds = model.estimates([q["x"] for q in qs], weights)
        rank = 0.8 * preds[:, 0] + 0.2 * preds[:, 1] - 0.28 * preds[:, 2]
        i = int(rank.argmax())
        score.append(rank[i])
        delta.append(qs[i]["delta"])
        simple.append(r["simple"])
    score, delta, simple = np.array(score), np.array(delta), np.array(simple, bool)
    best = None
    for cutoff in [1.01, *np.arange(0.08, 0.831, 0.025)]:
        kept = score >= cutoff
        v = delta[kept].sum(0)
        if v[0] < 0 or v[2] < -1e-6 or v[1] > v[0] or delta[kept & simple, 1].sum() > 0:
            continue
        rank = (float(model.release_value(v)), -int(kept.sum()), float(cutoff))
        if best is None or rank > best[0]:
            best = rank, float(cutoff), v.tolist()
    _, cutoff, change = best
    policy = {**whole_card["policy"], "branchCut": cutoff if cutoff < 1 else None}
    atomic_json(model.CARD, dict(version=model.VERSION, sha256=model.signature(), policy=policy))
    atomic_json(
        geo.OUT / "branch-training.json",
        dict(
            trainingIds=ids,
            calibrationIds=valid,
            rows=len(rows),
            positive=int(y[:, 0].sum()),
            calibrationChange=change,
            policy=policy,
            code=model.DIGEST(__file__),
            checkpoint=model.DIGEST(model.CARD),
        ),
    )
    print(
        "Branches",
        len(ids),
        len(x),
        int(y[:, 0].sum()),
        "calibration",
        len(cal),
        change,
        policy,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit"))
    if p.parse_args().stage == "prepare":
        with ProcessPoolExecutor(4, initializer=dev.roster.base.data.init) as pool:
            list(pool.map(packet, jobs()))
    else:
        fit()
