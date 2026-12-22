"""Learn safe withdrawals from surveyed endpoints, real detector pairs and the twelve gap patterns."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import reference_agreement as agreement
from .. import roof_fold_endpoints as model
from ..scene_training import atomic_json
from . import fresh_fold_roofs as fresh
from .edit_crest_weights import write_atomic_npz
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_parallel_folds import controls
from .fit_valley_network import WORK as DEV
from .fit_valley_network import case_keys
from .measure_line_continuity import CLASSES
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import areas, compact, compressed, records, saved
from .review_fold_pairs import QUEUE
from .train_valley_branches import export

WORK, REPORT = fresh.WORK, fresh.REPORT
ORIGINS = ("detector", "surveyNeighbours", "flaggedGeometry")


def jobs(split):
    old = areas(split) if split != "confirmation" else []
    return [tuple(j) for j in old] + [
        (tile, "v16-bern") for tile, tier in fresh.SPLITS.items() if tier == split
    ]


def iterator(split, job):
    if job[1] != "v16-bern":
        yield from records(split, job)
        return
    cache = WORK / "drawings" / (job[0] + ".json.gz")
    prior = model.previous.parent
    fingerprint = [digest(prior.REGISTRATION), digest(fresh.MANIFEST)]
    old = saved(cache) if cache.exists() else None
    if old is not None and old["fingerprint"] != fingerprint:
        raise ValueError("Previous drawings changed")
    drawings = {}
    for uid, photo, roof, g, refs, clf in fresh.cases(job[0]):
        geo = hashlib.sha256(roof.wkb).hexdigest()
        if old is None:
            out = prior.predict(photo, roof, g)
            item = dict(automatic=compact(out), review=compact(out["reviewCrests"]), roof=geo, g=g)
            drawings[uid] = item
        else:
            item = old["rows"].pop(uid)
            if (geo, g) != (item["roof"], item["g"]):
                raise ValueError("New roof geometry changed")
        yield uid, photo, roof, g, refs, clf, {**item["automatic"], "reviewCrests": item["review"]}
    if old is None:
        compressed(cache, dict(fingerprint=fingerprint, rows=drawings))
    elif old["rows"]:
        raise ValueError("A reserved building is missing")


@lru_cache(maxsize=1)
def patterns():
    info = read(REPORT / "pair-reviews.json")
    if info["queue"] != digest(QUEUE) or info["humanLabels"] != 0:
        raise ValueError("Unexpected diagnostic source")
    return info["roofs"]


def variants(frame, refs, rng):
    # Transfer the separation (metres), relative spans and angular mismatch of each
    # flagged pair to unrelated measured folds. The measured target is assigned afterwards.
    for kind, paths in refs.items():
        if kind not in model.previous.KINDS or not len(paths):
            continue
        choice = [r for r in patterns() if kind in r["kinds"]]
        for idx in rng.permutation(len(paths))[:2]:
            template = choice[int(rng.integers(len(choice)))]
            ex = np.asarray(template["points"]) * template["gsd"]
            anchor = (
                0
                if template["assessment"] == "A"
                else 1
                if template["assessment"].startswith("B,")
                else int(rng.integers(2))
            )
            if template["kinds"][anchor] != kind:
                anchor = 1 - anchor
            ref = np.asarray(paths[idx], float)
            if rng.random() < 0.5:
                ref = ref[::-1]
            axis, length = model.previous.continuity.unit(ref)
            normal = model.previous.continuity.perpendicular(axis)
            if length * frame.g < 1.5:
                continue
            base = ex[anchor]
            uv, size = model.previous.continuity.unit(base)
            side = model.previous.continuity.perpendicular(uv)
            loc = (
                ref[0]
                + rng.uniform(-0.04, 0.15) * length * axis
                + rng.normal(0, 0.13) * normal / frame.g
            )
            target_span = length * rng.uniform(0.70, 1.08)
            handed = rng.choice([-1, 1]) * rng.uniform(0.78, 1.22)
            drawn = []
            for k, pts in enumerate(ex):
                offset = (pts - base[0]) @ side
                mapped = (
                    loc
                    + ((pts - base[0]) @ uv / size * target_span)[:, None] * axis
                    + (handed * offset + rng.normal(0, 0.07, 2))[:, None] * normal / frame.g
                )
                drawn.append(
                    dict(
                        id=str(k),
                        kind=template["kinds"][k],
                        points=mapped.tolist(),
                        source="directRoofCrests",
                        score=float(rng.uniform(0.42, 0.97)),
                    )
                )
            if any(
                not frame.safe.buffer(0.08 / frame.g).covers(LineString(r["points"])) for r in drawn
            ):
                continue
            yield dict(lines=drawn, apexes=[]), template["object"]


def binding(row, refs, g, clf, cache):
    p = np.asarray(row["points"], float) * g
    key = p.tobytes()
    if key not in cache:
        hits = {}
        candidate = LineString(p)
        buffer = candidate.buffer(agreement.LINE_DISTANCE_M, cap_style="flat")
        for k in model.previous.KINDS:
            for i, r in enumerate(refs[k]):
                q = np.asarray(r) * g
                if agreement.lines_match(p, q):
                    reference = LineString(q)
                    near = reference.buffer(agreement.LINE_DISTANCE_M, cap_style="flat")
                    if (
                        candidate.intersection(near).length < 0.5 * candidate.length
                        or reference.intersection(buffer).length < 0.5 * reference.length
                    ):
                        continue
                    direct = np.linalg.norm(p - q, axis=1)
                    reverse = np.linalg.norm(p[::-1] - q, axis=1)
                    err = direct if direct.sum() <= reverse.sum() else reverse
                    hits[(k, i)] = err
        laser = -1 if clf is None else int(clf([row["points"]])[0])
        cache[key] = (hits, laser)
    return cache[key]


def labels(obs, layer, refs, g, clf, cache):
    rows = [layer["lines"][i] for i in obs.indices]
    targets = [binding(row, refs, g, clf, cache) for row in rows]
    result = []
    for a, b in ((0, 1), (1, 0)):
        av, al = targets[a]
        bv, bl = targets[b]
        valid = [key for key in av if key[0] == rows[a]["kind"]]
        # Loss of a distinct measured fold, its correctly typed prediction, or its
        # supported ending is an explicit negative even if the other ray looks bright.
        if set(bv) - set(valid) or (
            bl > 0 and (bl != CLASSES[rows[a]["kind"]] or not valid and al != bl)
        ):
            result.append(0)
            continue
        if bv:
            shared = [k for k in bv if k in valid]
            if not shared or any(np.any((bv[k] < 0.6) & (av[k] > 0.95)) for k in shared):
                result.append(0)
                continue
            improvement = min(float(bv[k].mean() - av[k].mean()) for k in shared)
            result.append(int(improvement > 0.35))
            continue
        if clf is not None and bl < 0:
            result.append(-1)
            continue
        result.append(int(bool(valid) or al == CLASSES[rows[a]["kind"]]))
    return result


def observations(arg):
    split, job = arg
    cv2.setNumThreads(1)
    xs = []
    ys = []
    groups = []
    uids = []
    templates = Counter()
    unknown = 0
    for uid, photo, roof, g, refs, clf, old in iterator(split, job):
        uids.extend(case_keys(job, [uid]))
        frame = model.Aerial(photo, roof, g)
        cache = {}
        seen = set()
        rng = np.random.default_rng(
            int(hashlib.sha256((job[0] + uid + "16").encode()).hexdigest()[:16], 16)
        )

        def add(layer, pair, t, answer, ident=None, frame=frame, seen=seen):
            nonlocal unknown
            values = model.features(frame, layer, pair)
            for x, y in zip(values, answer, strict=True):
                key = x.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if y < 0:
                    unknown += 1
                    continue
                xs.append(x)
                ys.append(y)
                groups.append(t)
                if ident:
                    templates[ident] += 1

        for layer in layers(old).values():
            for p in model.previous.inspect(layer, frame):
                add(layer, p, 0, labels(p, layer, refs, g, clf, cache))
        if clf is None:
            layer, pairs, _ = controls(frame, refs, rng)
            for p in pairs:
                add(layer, p, 1, [0, 0])
        for layer, ident in variants(frame, refs, rng):
            for p in model.previous.inspect(layer, frame):
                add(layer, p, 2, labels(p, layer, refs, g, clf, cache), ident)
    path = WORK / "training" / (job[0] + "-" + job[1] + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic_npz(
        path,
        dict(
            x=np.array(xs, dtype="f").reshape(-1, len(model.FEATURES)),
            y=np.array(ys, dtype="i"),
            group=np.array(groups, dtype="i"),
            ids=json.dumps(uids),
            templates=json.dumps(templates),
            unknown=unknown,
            implementation=digest(model.__file__),
            trainingCode=digest(__file__),
        ),
    )
    return path


def fit(workers):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(observations, [("train", j) for j in jobs("train")]))
    xx = []
    yy = []
    oo = []
    ids = []
    templates = Counter()
    unknown = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if str(z["implementation"]) != digest(model.__file__) or str(
                z["trainingCode"]
            ) != digest(__file__):
                raise ValueError("Feature implementation changed")
            xx.append(z["x"])
            yy.append(z["y"])
            oo.append(z["group"])
            ids.extend(json.loads(str(z["ids"])))
            unknown += int(z["unknown"])
            templates.update(json.loads(str(z["templates"])))
    roster = {tuple(k) for k in ids}
    original = read(DEV / "dev-ids.json")
    if (
        len(ids) != len(roster)
        or not set(map(tuple, original["train"])) <= roster
        or roster & set(map(tuple, original["validation"]))
    ):
        raise ValueError("Training geography changed")
    if set(templates) != {r["object"] for r in patterns()}:
        raise ValueError("One flagged geometry was missing in training")
    x, y, group = np.concatenate(xx), np.concatenate(yy), np.concatenate(oo)
    estimator = HistGradientBoostingClassifier(
        max_iter=135,
        max_depth=5,
        max_leaf_nodes=19,
        min_samples_leaf=24,
        l2_regularization=4.5,
        learning_rate=0.065,
        early_stopping=False,
        random_state=1616,
    )
    with threadpool_limits(limits=3):
        estimator.fit(x, y, sample_weight=np.choose(group, [3.0, 6.0, 1.0]))
        weights = export(estimator)
        portion = x[:: max(1, len(x) // 500)]
        if not np.allclose(
            model.previous.valley_branches.probabilities(portion, weights),
            estimator.predict_proba(portion)[:, 1],
            atol=1e-8,
        ):
            raise ValueError("Portable classifier differs")
    output = WORK / "weights.npz"
    write_atomic_npz(output, weights)
    totals = {
        label: dict(
            keep=int(((group == i) & (y == 0)).sum()), withdraw=int(((group == i) & (y == 1)).sum())
        )
        for i, label in enumerate(ORIGINS)
    }
    atomic_json(
        WORK / "fit.json",
        dict(
            model=digest(model.__file__),
            weights=digest(output),
            queue=digest(QUEUE),
            caseReviews=digest(REPORT / "pair-reviews.json"),
            inputs=digest(fresh.MANIFEST),
            trainingCode=digest(__file__),
            ids=sorted(ids),
            roofs=len(ids),
            newRoofs=len(roster) - len(original["train"]),
            unknown=unknown,
            templates=templates,
            examples=totals,
        ),
    )
    print("Fit", len(roster), totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    fit(parser.parse_args().workers)
