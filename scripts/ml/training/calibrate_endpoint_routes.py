"""Learn which generated endpoints are real valleys, then set the drawing rule on separate roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import valley_endpoint_release as release
from ..scene_training import atomic_json
from . import train_valley_endpoint_field as train
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import export, matching

model = train.model
OUT = train.OUT


def directory():
    return train.study.WORK / (
        "gating-"
        + train.dev.digest(release.__file__)[:12]
        + train.dev.digest(release.ROUTES)[:12]
        + train.dev.digest(model.WEIGHTS)[:12]
    )


def path(job):
    s, (t, _), i = job
    return directory() / f"{s}-{t}-{i}.json.gz"


def collect(job):
    dest = path(job)
    if dest.exists():
        return
    split, (tile, region), part = job
    used = set(train.dev.prior.old.read(OUT / "training.json")["trainRoofs"])
    rows = []
    with (
        np.load(model.WEIGHTS, allow_pickle=False) as wf,
        np.load(release.ROUTES, allow_pickle=False) as wr,
    ):
        weights, route = dict(wf), dict(wr)
    for uid, image, roof, g, truth, _ in train.dev.development((tile, region), split, part):
        if uid in used:
            if split != "train":
                raise ValueError("Reused location training roof for calibration")
            continue
        if split == "train" and not train.model.Endpoints(image, roof, g).anchors:
            continue
        base, _ = train.batch.previous(uid, image, roof, g)
        opts = release.options(image, roof, g, base, weights, route)
        pts = np.asarray([r["points"] for r in opts]).reshape(-1, 2, 2)
        labels = matching(np.asarray(truth["valley"]).reshape(-1, 2, 2) * g, pts * g).any(0)
        for r, y in zip(opts, labels, strict=True):
            r["matched"] = bool(y)
        row = dict(id=uid, options=opts)
        if split == "validation":
            row.update(
                base=base,
                refs=truth,
                g=g,
                ring=list(roof.exterior.coords),
                holes=[list(r.coords) for r in roof.interiors],
            )
        rows.append(row)
    compressed(dest, rows)
    print(split, tile, part, len(rows), sum(len(r["options"]) for r in rows), flush=True)


def gain(refs, base, graph, g):
    def measured(layer):
        pred = [
            (np.asarray(q["points"]) * g).tolist() for q in layer["lines"] if q["kind"] == "valley"
        ]
        return train.dev.prior.old.human.compare(refs, pred, True)

    after = measured(graph)
    return [
        after["matched"] - base["matched"],
        after["confirmedFalsePositives"] - base["confirmedFalsePositives"],
        after["matchedM"] - base["matchedM"],
    ]


def evaluate_roof(payload):
    r, params = payload
    opts = r["options"]
    base = r["base"]
    g = r["g"]
    ref = [
        (k, (np.array(p) * g).tolist()) for k in ("ridge", "hip", "valley") for p in r["refs"][k]
    ]
    score = train.dev.prior.old.human.compare(
        ref,
        [(np.array(q["points"]) * g).tolist() for q in base["lines"] if q["kind"] == "valley"],
        True,
    )
    if not opts:
        return []
    modes = ("endpoint", "outlet", "combined")
    scores = {
        m: {b["anchor"]: b["score"] for b in release.sorted_options(opts, params, m)} for m in modes
    }
    roof = Polygon(r["ring"], r["holes"])
    out = []
    for q in opts:
        # Evaluate the actual snapped, deduplicated single-line proposal once, then reuse its score across thresholds.
        updated = model.apply(
            base, roof, g, [q], dict(minimum=0, limit=1, snapM=0.45, replaceOpen=True)
        )
        if updated["lines"] == base["lines"]:
            continue
        result = gain(ref, score, updated, g)
        out.append(
            dict(
                id=r["id"],
                anchor=q["anchor"],
                scores={m: scores[m][q["anchor"]] for m in modes},
                gain=result,
            )
        )
    return out


def choose(rows):
    records = []
    for mode in ("endpoint", "outlet", "combined"):
        bests = [max(opts, key=lambda r: r["scores"][mode]) for opts in rows if opts]
        allv = sorted({round(r["scores"][mode], 6) for r in bests})
        for t in allv:
            keep = [r for r in bests if r["scores"][mode] >= t]
            h, f, m = np.sum([r["gain"] for r in keep], axis=0) if keep else [0, 0, 0]
            if len(keep) < 3:
                continue
            records.append(
                dict(
                    mode=mode,
                    minimum=t,
                    changed=len(keep),
                    moreMatches=int(h),
                    moreFalse=int(f),
                    moreMetres=round(float(m), 3),
                )
            )

    # Prefer branches that survive label-blind validation on several roofs; score false branches more heavily than misses.
    def utility(r):
        return (
            r["moreMatches"] - 1.25 * r["moreFalse"],
            r["moreMatches"],
            r["moreMetres"],
            -r["changed"],
        )

    if not records:
        raise ValueError("No active validation policies")
    winner = max(records, key=utility)
    return winner, sorted(records, key=utility, reverse=True)[:15]


def fit(workers):
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("Test drawings already frozen")
    split = {
        k: [r for j in train.parts(k) for r in saved(path(j))] for k in ("train", "validation")
    }
    ids = {k: {r["id"] for r in rows} for k, rows in split.items()}
    known = set(train.dev.prior.old.read(OUT / "training.json")["trainRoofs"])
    if (
        ids["train"] & known
        or ids["train"] & ids["validation"]
        or (known | ids["train"] | ids["validation"]) & train.study.roster()
    ):
        raise ValueError("Endpoint splits overlap")
    xs = []
    ys = []
    ws = []
    for r in split["train"]:
        opts = r["options"]
        xs.extend(q["x"] for q in opts)
        ys.extend(q["matched"] for q in opts)
        ws.extend([1 / max(1, len(opts) / 6) ** 0.5] * len(opts))
    x = np.array(xs, np.float32)
    y = np.array(ys)
    w = np.array(ws) * np.where(y, 3, 1)
    gate = HistGradientBoostingClassifier(
        max_leaf_nodes=7,
        max_iter=70,
        min_samples_leaf=20,
        l2_regularization=7,
        learning_rate=0.07,
        early_stopping=False,
        random_state=3421,
    )
    with threadpool_limits(limits=2):
        gate.fit(x, y, sample_weight=w)
        params = export(gate)
    np.savez_compressed(release.GATE, **params)
    with ProcessPoolExecutor(workers, initializer=train.dev.init) as pool:
        valid = list(pool.map(evaluate_roof, ((r, params) for r in split["validation"])))
    winner, top = choose(valid)
    rule = {k: winner[k] for k in ("mode", "minimum")}
    rule.update(limit=1, snapM=0.45, replaceOpen=True)
    cfg = dict(
        version=model.VERSION,
        weights=train.dev.digest(model.WEIGHTS),
        parent=model.parent.registered(),
        code=train.dev.digest(model.__file__),
        routeCode=train.dev.digest(release.routes.__file__),
        releaseCode=train.dev.digest(release.__file__),
        routeWeights=train.dev.digest(release.ROUTES),
        outletWeights=train.dev.digest(release.GATE),
        rule=rule,
        training=train.dev.digest(OUT / "training.json"),
        pairs=train.dev.digest(train.PAIRS),
    )
    compressed(OUT / "validation-options.json.gz", valid)
    atomic_json(
        OUT / "calibration.json",
        dict(
            trainRoofs=sorted(ids["train"]),
            validationRoofs=sorted(ids["validation"]),
            learnedProposals=len(y),
            positiveProposals=int(y.sum()),
            winner=winner,
            alternatives=top,
        ),
    )
    atomic_json(model.CARD, cfg)
    print(
        "Validation",
        len(valid),
        "gate fit",
        len(ids["train"]),
        "on",
        len(y),
        int(y.sum()),
        "selected",
        winner,
        flush=True,
    )


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("stage", choices=("collect", "fit"))
    c.add_argument("--workers", type=int, default=7)
    a = c.parse_args()
    if a.stage == "fit":
        fit(a.workers)
    else:
        with ProcessPoolExecutor(a.workers, initializer=train.dev.init) as pool:
            list(pool.map(collect, [*train.parts("validation"), *train.parts("train")]))
