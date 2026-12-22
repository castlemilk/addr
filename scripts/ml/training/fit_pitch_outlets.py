"""Train a single-outlet alignment score on real survey creases with perturbed direction and length."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import pitch_outlet_model as model
from ..scene_training import atomic_json
from . import fit_connected_pitches as first
from . import pitch_outlet_roster as geo
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays


def coverage(stations, length, angle):
    along = stations * np.cos(angle)
    return np.mean(np.hypot(stations * np.sin(angle), along - along.clip(0, length)) <= 0.45)


def examples(im, roof, g, refs, uid):
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big"))
    paths = []
    targets = []
    groups = []
    t = (np.arange(48) + 0.5) / 48
    for kind in ("valley", "hip"):
        accepted = 0
        for line in refs[kind]:
            p = np.asarray(line)
            distances = [roof.boundary.distance(Point(a)) * g for a in p]
            if min(distances) > 0.6 or max(distances) < 1:
                continue
            if distances[0] > distances[1]:
                p = p[::-1]
            d = p[1] - p[0]
            length = np.linalg.norm(d) * g
            if not 1.5 < length < 24:
                continue
            unit = d * g / length
            normal = unit[::-1] * [-1, 1]
            indexes = []
            for _ in range(12):
                phi = np.radians(rng.uniform(-19, 19))
                factor = rng.uniform(0.65, 1.35)
                direction = unit * np.cos(phi) + normal * np.sin(phi)
                probe = np.array([p[0], p[0] + direction * length * factor / g])
                if not roof.buffer(0.16 / g).covers(Point(probe[1])):
                    continue
                # Bidirectional coverage rewards reaching the far junction and penalises an overshoot.
                truth = t * length
                test = t * length * factor
                a, b = coverage(truth, length * factor, phi), coverage(test, length, phi)
                indexes.append(len(paths))
                paths.append(probe)
                targets.append(float(2 * a * b / max(a + b, 1e-5)) if kind == "valley" else 0.0)
            if len(indexes) > 1 and kind == "valley":
                groups.append(indexes)
            accepted += 1
            if accepted >= (6 if kind == "valley" else 2):
                break
    if not paths:
        return None
    return dict(
        x=model.features(im, roof, g, paths).tolist(),
        y=targets,
        lengths=(np.linalg.norm(np.diff(paths, axis=1), axis=2)[:, 0] * g).tolist(),
        groups=groups,
    )


def file(job):
    return geo.WORK / ("outlets-" + "-".join(map(str, job[:3])) + ".gz")


def packet(job):
    out = []
    for r in saved(first.dev.path(job))["rows"]:
        with Image.open(first.dev.PHOTO / (r["id"] + ".png")) as im:
            ex = examples(
                im,
                Polygon(r["ring"], r["holes"]),
                r["g"],
                {"valley": r["ref"], **r["crests"]},
                r["id"],
            )
        out.append(dict(id=r["id"], example=ex))
    compressed(file(job), out)


def fit():
    tr = []
    ca = []
    for job in first.dev.PARTS():
        (ca if job[0] == "calibration" else tr).extend(saved(file(job)))
    ids = [r["id"] for r in tr + ca]
    held = {r["id"] for r in saved(first.roster.OUT / "drawings.json.gz")}
    held.update(r["id"] for v in saved(geo.OUT / "footprints.json.gz").values() for r in v)
    if len(set(ids)) != len(ids) or held.intersection(ids):
        raise ValueError("A building crossed the outlet training split")
    examples = [r["example"] for r in tr if r["example"]]
    x = np.concatenate([r["x"] for r in examples])
    y = np.concatenate([r["y"] for r in examples])
    est = ExtraTreesRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=4,
        max_features=0.86,
        random_state=5081,
        n_jobs=3,
    )
    est.fit(x, y, sample_weight=np.where(y > 0, 2.0, 1.0))
    head = first.dev.old.prep.arrays(est)
    np.testing.assert_allclose(
        model.parent.estimates(x[::31], head)[:, 0], est.predict(x[::31]), atol=1e-7
    )
    save_arrays(model.WEIGHTS, **head)
    totals = np.zeros(6)
    count = 0
    widths = [0.0, 0.025, 0.05, 0.10, 0.18, 0.30]
    for r in ca:
        e = r["example"]
        if not e or not e["groups"]:
            continue
        score = model.parent.estimates(e["x"], head)[:, 0]
        for group in e["groups"]:
            for i, j in zip(group[::2], group[1::2], strict=False):
                for k, w in enumerate(widths):
                    better = max(
                        (v for v in (i, j) if score[v] >= max(score[i], score[j]) - w),
                        key=lambda v: e["lengths"][v],
                    )
                    totals[k] += e["y"][better]
                count += 1
    which = max(range(len(widths)), key=lambda k: (totals[k], -widths[k]))
    sig = dict(
        engine=model.DIGEST(model.__file__),
        weights=model.DIGEST(model.WEIGHTS),
        parent=model.DIGEST(model.parent.CARD),
    )
    atomic_json(model.CARD, dict(version=model.VERSION, sha256=sig, tieWidth=widths[which]))
    atomic_json(
        geo.OUT / "training.json",
        dict(
            trainingIds=[r["id"] for r in tr],
            calibrationIds=[r["id"] for r in ca],
            trainingRays=len(x),
            positiveRays=int((y > 0).sum()),
            calibrationPairs=count,
            tieWidth=widths[which],
            code=model.DIGEST(__file__),
            checkpoint=model.DIGEST(model.CARD),
        ),
    )
    print(len(x), "training rays", count, "selection pairs", widths[which], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit"))
    if p.parse_args().stage == "prepare":
        with ProcessPoolExecutor(4, initializer=first.dev.roster.base.data.init) as pool:
            list(pool.map(packet, first.dev.PARTS()))
    else:
        fit()
