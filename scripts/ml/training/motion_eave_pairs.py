"""Secondary experiment. Train camera motion separately from endpoint error using development geometry."""

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate
from sklearn.ensemble import ExtraTreesRegressor

from ..roof_corner_anchors import spans
from . import calibrate_eave_pairs as cal
from . import corner_eave_pairs as corner
from . import predict_eave_pairs as pred
from . import solve_eave_pairs as s
from . import train_eave_pairs as train
from .capture_eave_pairs import BASE, OUT, WORK, digest, verify
from .infer_roof_decoder import development
from .train_eave_observer import seal

FILE = train.MODELS / "motion.joblib"
FIT = OUT / "motion-fit.json"


def regress(n, values, weight):
    # Reweight normal errors symmetrically. Opposite eaves can vote for the same camera shift.
    w = weight.copy()
    for _ in range(4):
        shift = np.linalg.solve(n.T @ (w[:, None] * n) + 0.025 * np.eye(2), n.T @ (w * values))
        w = weight / np.maximum(1.0, abs(values - n @ shift) / 0.32)
    return shift


def evidence(engines, img, key, roof, g):
    engine, previous = engines
    z = engine.score(img, roof, g, key)
    out, _ = previous.infer(img, roof, g, key)
    vote = s.align(roof, g, z["joint"])
    motion = np.array(vote["motion"]) if vote else np.zeros(2)
    _, t, n, length = spans(roof)
    metres = length * g
    pieces = [np.minimum(20.0, metres), np.full(len(n), min(len(n), 22))]
    pieces.extend([np.sum(t * np.roll(t, j, 0), 1) for j in (-1, 1)])
    pieces.extend([n @ motion, np.full(len(n), vote["strength"] if vote else 0.0)])
    centres = []
    for method, limit in [("joint", 1.0), ("colour", 3.0), ("sam", None), ("rgb", None)]:
        if limit is not None:
            opts = s.propose(roof, g, z[method], [0.0, 0.0], limit)
            ends = np.asarray([e["ends"] for e in opts])
            centre = ends.mean(1)
            quality = np.array([e["support"] for e in opts])
            pieces.extend([ends[:, 0], ends[:, 1], ends[:, 0] - ends[:, 1]])
        else:
            centre, quality = out[method]
        weight = quality * np.minimum(metres, 9) * (metres >= 1)
        projected = n @ regress(n, centre, weight)
        pieces.extend([centre, quality, projected, centre - projected])
        centres.append(centre - projected)
    pieces.extend([np.mean(centres, axis=0), np.std(centres, axis=0)])
    return np.stack(pieces, axis=1), motion


def samples(role):
    if role == "train":
        gsd = {r["sha"]: r["g"] for r in train.prior.sources().values()}
        for item in train.roster.training_set():
            path = BASE.parent / item["photo"]
            key = digest(path)
            with Image.open(path) as im:
                img = np.array(im.convert("RGB"))
            yield img, key, Polygon(item["xy"]), gsd[key], item["used"]
    else:
        for _, kind, img, p, g, key, _ in development("calibration"):
            if kind == "intact":
                yield img, key, p, g, np.flatnonzero(spans(p)[3] * g >= 1.0)


def bank(engines, role):
    rng = np.random.default_rng(9214 if role == "train" else 9015)
    cache = WORK / ("motion-" + role + ".npz")
    if cache.exists():
        with np.load(cache) as d:
            if str(d["script"]) != digest(__file__):
                raise ValueError("Cache drift")
            return d["features"], d["labels"], d["moves"]
    features = []
    labels = []
    moves = []
    for img, key, y, g, valid in samples(role):
        angle_cases = list(corner.angled(y, g))
        a, t, n, lens = spans(y)
        for j in range(5):
            p = y
            if j in [1, 2] and angle_cases:
                p = angle_cases[rng.integers(len(angle_cases))][1]
            if j == 3:
                i = rng.choice(valid)
                delta = rng.choice([-1, 1]) * rng.uniform(0.35, 1.35)
                ends = [
                    dict(
                        reason="eligible",
                        support=1.0,
                        ends=[delta, delta] if k == i else [0.0, 0.0],
                    )
                    for k in range(len(t))
                ]
                p, _ = s.fit(y, g, img.shape[1::-1], ends, 0.0)
            xy = np.zeros(2) if j == 0 else rng.uniform(-1.35, 1.35, size=2)
            q = translate(p, *(-xy / g))
            if not q.is_valid or q.is_empty:
                continue
            coords, _, normals, _ = spans(p)
            if len(coords) != len(a):
                continue
            # Intersect the original supporting line with each new endpoint's normal.
            cosine = (normals * n).sum(1)
            if (cosine < 0.8).any():
                continue
            v = (a - coords) * g
            residuals = np.stack(
                [(v * n).sum(1) / cosine, (np.roll(v, -1, 0) * n).sum(1) / cosine], 1
            )
            x, base = evidence(engines, img, key, q, g)
            good = np.zeros(len(t), bool)
            good[valid] = True
            features.append(x)
            labels.append(
                np.column_stack([normals @ xy, residuals, good, normals, np.minimum(lens * g, 9.0)])
            )
            moves.append([len(x), *xy, *base])
    data = np.concatenate(features), np.concatenate(labels), np.asarray(moves)
    np.savez(cache, script=digest(__file__), features=data[0], labels=data[1], moves=data[2])
    return data


def fit(features, target):
    use = target[:, 3] > 0
    return [
        ExtraTreesRegressor(
            n_estimators=72,
            max_depth=13,
            min_samples_leaf=4,
            max_features=0.75,
            random_state=911,
            n_jobs=1,
        ).fit(features[use], target[use, sl])
        for sl in (0, slice(1, 3))
    ]


def infer(models, x, n, span):
    common, ends = [m.predict(x) for m in models]
    xy = regress(n, common, np.minimum(span, 9) * (span >= 1))
    changes = [
        dict(
            reason="eligible"
            if d >= 1 and abs(a - b) <= d * 0.26 and max(abs(a), abs(b)) >= 0.18
            else "held",
            ends=[float(a), float(b)],
            support=1.0,
        )
        for d, (a, b) in zip(span, ends, strict=True)
    ]
    return xy, changes


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    verify()
    engines = cal.Engine(), pred.old.Engine()
    x, t, rows = bank(engines, "train")
    print("Development", len(x), len(rows))
    models = fit(x, t)
    if not FILE.exists():
        with FILE.open("xb") as f:
            joblib.dump(models, f, compress=3)
    loaded = joblib.load(FILE)
    q, truth, moves = bank(engines, "calibration")
    start = 0
    trials = []
    if not all(
        np.array_equal(m.predict(q), z.predict(q)) for m, z in zip(models, loaded, strict=True)
    ):
        raise ValueError("Reload")
    for count, dx, dy, bx, by in moves:
        sl = slice(start, start + int(count))
        start += int(count)
        xy, changes = infer(models, q[sl], truth[sl, 4:6], truth[sl, 6])
        proposed = np.array(
            [e["ends"] if e["reason"] == "eligible" else [0.0, 0.0] for e in changes]
        )
        valid = truth[sl, 3] > 0.0
        target = truth[sl, 1:3][valid]
        d = np.array([dx, dy])
        trials.append(
            dict(
                zero=float(np.linalg.norm(d)),
                base=float(np.linalg.norm([bx - dx, by - dy])),
                fit=float(np.linalg.norm(xy - d)),
                before=int((abs(target).max(1) > 0.35).sum()),
                after=int((abs(proposed[valid] - target).max(1) > 0.35).sum()),
            )
        )
    seal(
        FIT,
        dict(
            source=digest(__file__),
            model=digest(FILE),
            cases=len(rows),
            labels=len(t),
            calibration=trials,
            plan=digest(OUT / "motion-plan.md"),
            parent=digest(pred.LOCK),
        ),
    )
    print("Calibration", len(trials), {k: np.mean([r[k] for r in trials]) for k in trials[0]})


if __name__ == "__main__":
    main()
