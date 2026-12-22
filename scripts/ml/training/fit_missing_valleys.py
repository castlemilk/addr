"""Learn which proposed new branches to draw, using other roofs for fitting and calibration."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import missing_valleys as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import fit_valley_edge_routes as geometry
from . import missing_valley_inputs as data
from . import missing_valley_roster as roster
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export
from .valley_span_metrics import measure

SCORERS = ("scorer", "scorer-west")


def paths(area, t):
    folder = roster.WORK / "features"
    return folder / (area + "-" + t + ".json.gz"), folder / (area + "-" + t + ".npz")


def feature_job(job):
    area, t = job
    if area not in (*SCORERS, "calibration"):
        raise ValueError("Test roofs cannot supply training weights or thresholds")
    bases = data.base(*job)
    rows = []
    xx = []
    yy = []
    ww = []
    for uid, im, roof, g, truth in data.references(*job):
        b = bases[uid]
        raw = b["base"]
        if b["input"] != roster.old.run.batch.fingerprint(im, roof, g):
            raise ValueError("Development image changed")
        opts, x = model.features(im, roof, g, raw, b["candidates"])
        original = (
            np.array([q["points"] for q in raw["lines"] if q["kind"] == "valley"]).reshape(-1, 2, 2)
            * g
        )
        assigned = {i for i, j in line_match_pairs(truth.tolist(), original.tolist())}
        miss = np.array([v for j, v in enumerate(truth) if j not in assigned]).reshape(-1, 2, 2)
        pts = np.array([q["points"] for q in opts]).reshape(-1, 2, 2) * g
        rate = geometry.agreement(miss, pts)
        best = rate.max(0, initial=0)
        y = np.stack([best > 0, best >= 0.90], 1)
        if len(opts):
            xx.append(x)
            yy.append(y)
            weights = np.full(len(x), 1 / max(1, len(x) / 70) ** 0.45)
            if len(miss):
                to = rate.argmax(0)
                for j in range(len(miss)):
                    pos = (to == j) & (best > 0)
                    weights[pos] *= 1 / max(1, pos.sum() / 3) ** 0.68
            ww.append(weights)
        rows.append(
            dict(
                id=uid,
                tile=t,
                g=g,
                options=opts,
                truth=truth.tolist(),
                base=original.tolist(),
                candidateHits=int((rate.max(1, initial=0) > 0).sum()),
                misses=len(miss),
            )
        )
    p, z = paths(*job)
    compressed(
        p,
        dict(
            network=model.edge.digest(model.NETWORK),
            features=model.edge.digest(model.__file__),
            rows=rows,
        ),
    )
    np.savez_compressed(z, x=np.concatenate(xx), y=np.concatenate(yy), weight=np.concatenate(ww))
    print(
        "Branch samples",
        area,
        t,
        len(rows),
        sum(r["candidateHits"] for r in rows),
        "/",
        sum(r["misses"] for r in rows),
        "missing marks with candidate",
        flush=True,
    )


def read(areas):
    rows = []
    features = []
    labels = []
    weights = []
    for area in areas:
        for job in data.jobs(area):
            p, z = paths(*job)
            doc = saved(p)
            if (doc["network"], doc["features"]) != (
                model.edge.digest(model.NETWORK),
                model.edge.digest(model.__file__),
            ):
                raise ValueError("New-branch training features changed")
            rows.extend(doc["rows"])
            with np.load(z, allow_pickle=False) as f:
                features.append(f["x"])
                labels.append(f["y"])
                weights.append(f["weight"])
    return rows, np.concatenate(features), np.concatenate(labels), np.concatenate(weights)


def train():
    rows, x, y, w = read(SCORERS)
    ids = [r["id"] for r in rows]
    fitted = set(roster.old.earlier.read(roster.OUT / "detector-fit.json")["trainingIds"])
    reserved = {u for _, u in roster.previous.drawings()} | data.dev.splits()["validation"]
    reserved |= {q["id"] for block in saved(roster.SHAPES).values() for q in block}
    if len(ids) != len(set(ids)) or (set(ids) & (reserved | fitted)) or fitted & reserved:
        raise ValueError("Branch ranker, detector and evaluation roofs must be disjoint")
    weights = {}
    for j, key in enumerate(("branch", "length")):
        pos = y[:, j]
        if pos.sum() < 5:
            raise ValueError("Too few actual valley positives")
        boost = np.sqrt(w[~pos].sum() / w[pos].sum())
        sample_weight = w * np.where(pos, boost, 1)
        for hard in (False, True):
            clf = HistGradientBoostingClassifier(
                max_iter=125 if hard else 65,
                max_leaf_nodes=15,
                max_depth=5,
                min_samples_leaf=25,
                learning_rate=0.07,
                l2_regularization=6,
                early_stopping=False,
                random_state=3715 + j,
            )
            with threadpool_limits(limits=4):
                clf.fit(x, pos, sample_weight=sample_weight)
                if not hard:
                    p = clf.predict_proba(x)[:, 1]
                    sample_weight = sample_weight * np.where(pos, 1, 1 + 2.2 * p)
                else:
                    head = export(clf)
                    if not np.allclose(
                        clf.predict_proba(x[::127])[:, 1],
                        model.edge.probabilities(x[::127], head),
                        atol=1e-6,
                    ):
                        raise ValueError("New-branch ranker export differs")
        weights.update({key + "_" + k: v for k, v in head.items()})
    save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        roster.OUT / "ranker-fit.json",
        dict(
            trainingIds=ids,
            trainingRoofs=len(ids),
            proposals=len(x),
            matchOptions=int(y[:, 0].sum()),
            fullOptions=int(y[:, 1].sum()),
            tiles=sorted({r["tile"] for r in rows}),
            separateFromDetector=True,
            weights=model.edge.digest(model.WEIGHTS),
        ),
    )
    print("Route scoring", len(rows), len(x), y.sum(0).tolist(), flush=True)


def calibrate():
    rows, x, _, _ = read(("calibration",))
    with np.load(model.WEIGHTS) as archive:
        scores = model.confidence(x, dict(archive))
    spans = np.split(scores, np.cumsum([len(r["options"]) for r in rows])[:-1])
    base = [measure(r["truth"], r["base"]) for r in rows]
    cache = {}
    trials = []
    for threshold in np.arange(0.12, 0.871, 0.015):
        total = np.zeros(7)
        by_tile = {}
        for j, (r, ss, orig) in enumerate(zip(rows, spans, base, strict=True)):
            take = tuple(model.select(r["options"], ss, r["g"], threshold))
            if not take:
                continue
            if (j, take) not in cache:
                added = np.array([r["options"][k]["points"] for k in take]) * r["g"]
                new = measure(r["truth"], r["base"] + added.tolist())
                cache[j, take] = geometry.metric.delta(orig, new)
            diff = cache[j, take]
            total += diff
            by_tile.setdefault(r["tile"], np.zeros(7))
            by_tile[r["tile"]] += diff
        hit, fp, full, ends, length, extra, lost = total
        trials.append(
            dict(
                threshold=round(float(threshold), 5),
                hits=int(hit),
                false=int(fp),
                full=int(full),
                bothEnds=int(ends),
                length=round(float(length), 3),
                unsupported=round(float(extra), 3),
                lost=int(lost),
                byTile={t: v.tolist() for t, v in by_tile.items()},
            )
        )
    # Choose on calibration only. Prefer a majority of confirmed additions and
    # gains in both districts, then maximise real recoveries and complete lines.
    options = [
        q
        for q in trials
        if q["hits"] >= 3
        and len(q["byTile"]) == len(set(r["tile"] for r in rows))
        and all(v[0] >= 1 for v in q["byTile"].values())
    ]
    if not options:
        options = [q for q in trials if q["hits"] > 0]
    if not options:
        raise ValueError("No separate validation branch was recovered")
    budget = next(
        b
        for b in (0.5, 1, 1.5, 2, 4, 1000)
        if any(
            q["hits"] >= max(3, 0.24 * max(t["hits"] for t in options))
            and q["false"] <= b * q["hits"]
            for q in options
        )
    )
    eligible = [
        q
        for q in options
        if q["false"] <= budget * q["hits"]
        and q["hits"] >= max(3, 0.24 * max(t["hits"] for t in options))
    ]
    best = max(
        eligible,
        key=lambda q: (
            2 * q["hits"]
            + q["full"]
            + 0.12 * q["length"]
            - 1.1 * q["false"]
            - 0.04 * q["unsupported"],
            q["threshold"],
        ),
    )
    card = dict(
        version=model.VERSION,
        threshold=best["threshold"],
        limit=6,
        model=model.edge.digest(model.__file__),
        fieldCode=model.edge.digest(model.field.__file__),
        network=model.edge.digest(model.NETWORK),
        weights=model.edge.digest(model.WEIGHTS),
        parent=model.edge.digest(model.previous.CARD),
    )
    atomic_json(model.CARD, card)
    atomic_json(
        roster.OUT / "calibration.json",
        dict(
            roofs=len(rows),
            roofIds=[r["id"] for r in rows],
            missed=sum(r["misses"] for r in rows),
            reachable=sum(r["candidateHits"] for r in rows),
            selected=best,
            allTrials=trials,
            checkpoint=model.edge.digest(model.CARD),
            detector=model.edge.digest(roster.OUT / "detector-fit.json"),
            ranker=model.edge.digest(roster.OUT / "ranker-fit.json"),
        ),
    )
    print("CALIBRATED", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("features", "fit", "calibrate"))
    p.add_argument("--areas", nargs="+", default=[*SCORERS, "calibration"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if (roster.OUT / "drawing-seal.json").exists():
        raise ValueError("This version is already sealed")
    if a.stage == "features":
        with ProcessPoolExecutor(a.workers, initializer=roster.old.run.train.dev.init) as pool:
            list(pool.map(feature_job, [j for area in a.areas for j in data.jobs(area)]))
    else:
        if a.stage == "fit":
            train()
        calibrate()
