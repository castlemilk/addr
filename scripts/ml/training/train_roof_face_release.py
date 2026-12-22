"""Fit extra folds and summits only against independent measurements on development roofs."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import roof_face_release as deploy
from ..scene_training import atomic_json
from . import evaluate_roof_faces as metric
from . import roof_face_confirmation as hold
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import export

old, data, trial = metric.old, metric.data, metric.model


def observed(job, split, part):
    t, group = job
    with np.load(data.labels.FOLDER / split / (t + "-" + group + ".npz")) as pack:
        ids = sorted(
            (str(uid) for uid in pack["ids"]),
            key=lambda uid: hashlib.sha256(("segments-release/" + uid).encode()).digest(),
        )
    count = (
        (165 if split == "train" else 80) if group == "bern" else (10 if split == "train" else 6)
    )
    chosen = set(ids[:count][part::3] if group == "bern" else ids[:count])
    if group == "bern":
        folder, spec = data.labels.crests.bern_sets()[t]
        for uid, im, roof, g, shift, tris in data.labels.crests.registered_roofs(folder, t, spec):
            if uid in chosen:
                yield uid, im, roof, g, data.labels.swiss_lines(tris, g, shift), None, (shift, tris)
    else:
        for uid, im, roof, g, refs, judge in old.data.cases.fit.old.cases(job):
            if uid in chosen:
                yield uid, im, roof, g, refs, judge, None


def samples(arg):
    split, job, part = arg
    t, group = job
    folder = hold.WORK / (
        "features-" + old.digest(deploy.__file__)[:12] + old.digest(trial.CARD)[:12] + "-missed"
    )
    path = folder / (split + t + group + str(part) + ".json.gz")
    if path.exists():
        return saved(path)
    cv2.setNumThreads(1)
    import onnxruntime as ort

    ort.disable_telemetry_events()
    policy, w = metric.versions()
    result = {**{k: [] for k in deploy.FILES}, "ids": []}
    city = "Bern" if group == "bern" else "Christchurch"
    for uid, im, roof, g, refs, judge, survey in observed(job, split, part):
        layers = old.data.parent_graph(uid, city, im, roof, g)
        base = old.model.compute(im, roof, g, layers)
        raw = trial.compute(im, roof, g, base, policy, w)
        prior, faces, size, opts = deploy.features(im, roof, g, base, raw, training=False)
        for k in trial.KINDS:
            poses = [r["points"] for r, _ in opts[k]]
            if not poses:
                continue
            truth = np.asarray(refs.get(k, []), dtype=float).reshape(-1, 2, 2) * g
            base_rows = [r["points"] for r in base["lines"] if r["kind"] == k]
            used = {
                i
                for i, _ in old.human.line_match_pairs(
                    truth.tolist(), (np.asarray(base_rows) * g).tolist()
                )
            }
            uncovered = [q.tolist() for i, q in enumerate(truth) if i not in used]
            labels = judge(poses) if judge else None
            for j, (_, x) in enumerate(opts[k]):
                p = (np.asarray(poses[j]) * g).tolist()
                if old.human.line_match_pairs(uncovered, [p]):
                    label = 1
                elif labels is None or labels[j] >= 0 and labels[j] != trial.KINDS.index(k) + 1:
                    label = 0
                else:
                    continue
                result[k].append([x.tolist(), label])
        if survey is not None:
            a = np.asarray(refs["apex"], float).reshape(-1, 2)
            prev = np.asarray([r["point"] for r in base["apexes"]]).reshape(-1, 2)
            for r, x in opts["apex"]:
                dist = np.linalg.norm(a - r["point"], axis=1) * g
                fresh = (
                    len(a) > 0
                    and dist.min() <= 0.50
                    and (
                        not len(prev)
                        or np.linalg.norm(prev - a[dist.argmin()], axis=1).min() * g > 0.50
                    )
                )
                result["apex"].append([x.tolist(), int(fresh)])
            grid = metric.reference_grid(im, roof, g, *survey)
            fs = [metric.face_score(grid, ff, g) for ff in (prior, faces)]

            def accuracy(s):
                den = max(1, s["marked"] + s["drawn"])
                return (1.24 * s["matched"] + 0.76 * s["at75"]) / den

            result["faces"].append([size.tolist(), int(accuracy(fs[1]) > accuracy(fs[0]) + 0.005)])
        result["ids"].append([city, str(uid)])
    compressed(path, result)
    print(split, t, part, len(result["ids"]), flush=True)
    return result


def run():
    jobs = [
        (s, j, i)
        for s in ("train", "validation")
        for j in data.labels.crests.jobs(s)
        for i in (range(3) if j[1] == "bern" else range(1))
    ]
    sets = {s: {k: [] for k in (*deploy.FILES, "ids")} for s in ("train", "validation")}
    with ProcessPoolExecutor(9) as ex:
        for (s, _, _), r in zip(jobs, ex.map(samples, jobs), strict=True):
            for k, rows in r.items():
                sets[s][k].extend(rows)
    stats = {}
    cuts = {}
    for k in deploy.FILES:
        x, y = zip(*sets["train"][k], strict=True)
        a, b = zip(*sets["validation"][k], strict=True)
        b = np.asarray(b)
        # Select on separate roofs. Adding a correct fold removes one miss;
        # adding a wrong one costs one false positive. Retention is the fallback
        # if no addition reduces the total error count on these blocks.
        extra = []
        if k != "faces":
            for src in sorted(
                (
                    hold.WORK
                    / ("features-" + old.digest(deploy.__file__)[:12] + old.digest(trial.CARD)[:12])
                ).glob("train*.json.gz")
            ):
                extra.extend(saved(src)[k])
        sets_to_fit = [(x, y, "novel")]
        if extra:
            ex, ey = zip(*extra, strict=True)
            sets_to_fit.append((np.concatenate([x, ex]), np.concatenate([y, ey]), "all and novel"))
        best = (-1e9, 0, 0)
        selected = None
        for tx, ty, origin in sets_to_fit:
            for leaves in (5, 10, 18):
                with threadpool_limits(limits=1):
                    model = HistGradientBoostingClassifier(
                        max_iter=80,
                        learning_rate=0.055,
                        max_leaf_nodes=leaves,
                        min_samples_leaf=19,
                        l2_regularization=2.2,
                        early_stopping=False,
                        random_state=142,
                    ).fit(tx, ty)
                    pr = model.predict_proba(a)[:, 1]
                order = np.argsort(-pr, kind="stable")
                hits = np.cumsum(b[order])
                n = np.arange(len(order)) + 1
                gain = hits - (n - hits) * (1.0 if k != "faces" else 0.72)
                # Operate on whole tied score groups. Requiring multiple positive
                # examples avoids admitting a family from a single lucky guess.
                tail = np.r_[pr[order][:-1] != pr[order][1:], True]
                good = np.where(tail & (hits >= 2) & (gain > 0))[0]
                if len(good):
                    j = max(good, key=lambda i: (gain[i], -(n[i] - hits[i])))
                    value = (float(gain[j]), -int(n[j] - hits[j]), -leaves)
                    gate = float(pr[order[j]])
                else:
                    value = (0, 0, -leaves)
                    gate = 1.01
                if value > best:
                    best = value
                    selected = (model, gate, pr, origin, leaves)
        model, gate, pr, origin, leaves = selected
        weights = export(model)
        if not np.allclose(pr, deploy.probabilities(np.array(a), weights), atol=1e-7):
            raise ValueError("Production weights do not match training")
        np.savez_compressed(deploy.FILES[k], **weights)
        cuts[k] = gate
        hit = pr >= cuts[k]
        stats[k] = dict(
            train=len(y),
            positives=int(sum(y)),
            validation=len(b),
            available=int(b.sum()),
            accepted=int(hit.sum()),
            correct=int(b[hit].sum()),
            threshold=cuts[k],
            fit=origin,
            leaves=leaves,
        )
    if set(map(tuple, sets["train"]["ids"])) & set(map(tuple, sets["validation"]["ids"])):
        raise ValueError("A building occurs in both fitting sets")
    atomic_json(
        deploy.CARD,
        dict(
            version=deploy.VERSION,
            code=old.digest(deploy.__file__),
            parent=old.digest(trial.CARD),
            weights={k: old.digest(p) for k, p in deploy.FILES.items()},
            thresholds=cuts,
        ),
    )
    atomic_json(
        hold.OUT / "training.json",
        dict(
            registration=old.digest(deploy.CARD),
            frozenNetwork=old.digest(trial.CARD),
            stats=stats,
            roster={s: sets[s]["ids"] for s in sets},
        ),
    )
    print(stats, flush=True)


if __name__ == "__main__":
    run()
