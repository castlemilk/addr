"""Learn local two-ended corrections, with a separate model and codebook for each held-out tile."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_endpoint_routes as routes
from ..scene_training import atomic_json
from . import train_valley_endpoint_field as train
from .prepare_parallel_folds import compressed
from .train_valley_branches import export, matching

WEIGHTS = train.model.CARD.with_name(train.model.VERSION + "-routes.npz")


def codebook(records):
    points = []
    weights = []
    for r in records:
        g = r["metresPerPixel"]
        for p in r["pairs"]:
            d = routes.offsets(
                np.asarray(p["competingProposal"]) * g, np.asarray(p["surveyedValley"]) * g
            )
            for side in (1, -1):
                points.append((d * np.array([1, side])).ravel())
                weights.append(2 if not p["matchingProposals"] else 1)
    with threadpool_limits(limits=1):
        km = KMeans(n_clusters=26, n_init=8, random_state=3417).fit(points, sample_weight=weights)
    return km.cluster_centers_.reshape(-1, 2, 2)


def collect(tile, code):
    records = train.pairs()
    source, spec = train.dev.train.data.labels.crests.bern_sets()[tile]
    rows = []
    for uid, im, roof, g, _, _ in train.dev.train.data.labels.crests.registered_roofs(
        source, tile, spec
    ):
        if uid not in records:
            continue
        if train.batch.fingerprint(im, roof, g) != records[uid]["inputHash"]:
            raise ValueError("Roof pixels changed")
        bank = routes.Routes(im, roof, g)
        for k, item in enumerate(records[uid]["pairs"]):
            wrong = np.array(item["competingProposal"]) * g
            ref = np.array(item["surveyedValley"]) * g
            p, x = bank.bank_for_seed(wrong, code)
            feature = bank.descriptors(wrong, np.stack([ref, wrong]))
            ys = train.distances(p, ref[None])
            hard = not item["matchingProposals"]
            # Optimise the far end along with the line, downweighting distant easy negatives on the same seed.
            w = np.where(ys <= 0.7, 12 / max(1, (ys <= 0.7).sum()), 8 / max(1, (ys >= 1.05).sum()))
            take = (ys <= 0.7) | (ys >= 1.05)
            xx = np.vstack([x[take], feature])
            labels = np.r_[ys[take] <= 0.7, [True, False]]
            ww = np.r_[w[take], 3.0, 2.0] * (1.9 if hard else 1)
            rows.append(
                dict(
                    id=uid,
                    pair=k,
                    hard=hard,
                    tile=tile,
                    rawX=x,
                    rawP=p,
                    ref=ref,
                    wrong=wrong,
                    x=xx,
                    y=labels,
                    w=ww,
                )
            )
    return rows


def run(held):
    records = train.pairs()
    tiles = sorted({r["tile"] for r in records.values()})
    code = codebook([r for r in records.values() if r["tile"] != held])
    rows = [r for t in tiles for r in collect(t, code)]
    use = [r for r in rows if r["tile"] != held]
    x = np.vstack([r["x"] for r in use])
    y = np.concatenate([r["y"] for r in use])
    w = np.concatenate([r["w"] for r in use])
    w *= len(w) / w.sum()
    alg = HistGradientBoostingClassifier(
        max_iter=95,
        max_leaf_nodes=12,
        min_samples_leaf=24,
        learning_rate=0.07,
        l2_regularization=4,
        early_stopping=False,
        random_state=343,
    )
    with threadpool_limits(limits=1):
        alg.fit(x, y, sample_weight=w)
        params = export(alg)
        if not np.allclose(
            alg.predict_proba(x[::137])[:, 1],
            routes.field.probabilities(x[::137], params),
            atol=1e-6,
        ):
            raise ValueError("Different native route scores")
    if held == "all":
        np.savez_compressed(WEIGHTS, codebook=code, **params)
        return []
    np.savez_compressed(
        train.study.WORK / ("routes-without-" + held + ".npz"), codebook=code, **params
    )
    result = []
    for r in rows:
        if r["tile"] != held:
            continue
        ps = r["rawP"]
        ref = r["ref"]
        s = routes.field.probabilities(r["rawX"], params) if len(ps) else []
        prediction = ps[int(np.argmax(s))] if len(ps) else r["wrong"]
        order = min(
            (prediction, prediction[::-1]), key=lambda p: np.linalg.norm(p - ref, axis=1).sum()
        )
        result.append(
            dict(
                id=r["id"],
                pair=r["pair"],
                previouslyMissing=r["hard"],
                tile=held,
                searchMatch=bool(matching([ref], ps).any()),
                selectedMatch=bool(matching([ref], [order]).any()),
                farEndpointErrorM=round(float(np.linalg.norm(order[1] - ref[1])), 4),
                priorFarErrorM=round(float(np.linalg.norm(r["wrong"][1] - ref[1])), 4),
                drawnM=order.tolist(),
            )
        )
    print(held, len(result), sum(r["selectedMatch"] for r in result), flush=True)
    return result


def main():
    if (train.OUT / "drawing-seal.json").exists():
        raise ValueError("Independent drawings already frozen")
    tiles = sorted({q["tile"] for q in train.pairs().values()})
    with ProcessPoolExecutor(6, initializer=train.dev.init) as pool:
        rows = [r for b in pool.map(run, [*tiles, "all"]) for r in b]
    if (
        len({(r["id"], r["pair"]) for r in rows}) != 218
        or sum(r["previouslyMissing"] for r in rows) != 103
    ):
        raise ValueError("Pair coverage differs")
    compressed(train.OUT / "two-ended-training-results.json.gz", rows)
    stats = {}
    for name, part in [
        ("all", rows),
        ("previously missing", [r for r in rows if r["previouslyMissing"]]),
    ]:
        stats[name] = dict(
            total=len(part),
            reachable=sum(r["searchMatch"] for r in part),
            correct=sum(r["selectedMatch"] for r in part),
            medianFarErrorM=round(float(np.median([r["farEndpointErrorM"] for r in part])), 3),
            priorMedianFarErrorM=round(float(np.median([r["priorFarErrorM"] for r in part])), 3),
        )
    atomic_json(
        train.OUT / "route-training.json",
        dict(
            trainingPairs=train.dev.digest(train.PAIRS),
            rows=train.dev.digest(train.OUT / "two-ended-training-results.json.gz"),
            code=train.dev.digest(routes.__file__),
            weights=train.dev.digest(WEIGHTS),
            crossValidation=stats,
        ),
    )
    print(stats, flush=True)


if __name__ == "__main__":
    main()
