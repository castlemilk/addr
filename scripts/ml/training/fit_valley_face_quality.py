"""Learn which existing valley labels to retain using disjoint surveying blocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import roof_valley_face_quality as model
from ..scene_training import atomic_json
from . import fit_valley_face_cuts as initial
from . import valley_quality_roster as roster
from .fit_valley_edge_routes import tube_fraction
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export
from .valley_span_metrics import measure

data = initial.data
WORK, OUT = roster.WORK, roster.OUT


def signature(job):
    return [
        model.DIGEST(p)
        for p in (
            model.__file__,
            model.parent.CARD,
            __file__,
            data.cache_path(job),
            initial.batch_file(job),
        )
    ]


def cache(job):
    area, t, index, _ = job
    return WORK / f"features-{area}-{t}-{index}.json.gz"


def prepare(job):
    area, t, _, ids = job
    path = cache(job)
    sig = signature(job)
    if path.exists() and saved(path)["signature"] == sig:
        return
    bundle = saved(initial.batch_file(job))
    if bundle["source"] != initial.signature(job):
        raise ValueError("Stale valley candidates")
    by_id = {r["id"]: r for r in bundle["rows"]}
    parents = {r["id"]: r for r in saved(data.cache_path(job))["rows"]}
    card, heads = model.parent.registered()
    rows = []
    for uid, im, roof, g, *_ in data.fit.layout.development_roofs(area, t, set(ids)):
        row = by_id[uid]
        r = parents[uid]
        if r["input"] != data.fit.layout.first.old.run.batch.fingerprint(im, roof, g):
            raise ValueError("Missing registration")
        opts = row["options"]
        p = model.parent.probabilities(np.asarray(row["x"][: len(opts)]), heads)
        drawing = model.parent.apply(
            r["graph"], opts, p, model.parent.select(opts, p, card["rules"], r["graph"], g), g
        )
        field = model.parent.parent.joined.plane.field_model.infer(im, roof, g)
        x = model.attributes(im, roof, g, field, drawing, r["previous"])
        pts = [
            (np.asarray(e["points"]) * g).tolist()
            for e in drawing["lines"]
            if e["kind"] == "valley"
        ]
        logical = initial.line_match_pairs(row["truth"], pts)
        good = {j for _, j in logical}
        rows.append(
            dict(
                id=uid,
                x=x.tolist(),
                target=[i in good for i in range(len(pts))],
                points=pts,
                truth=row["truth"],
            )
        )
    if set(ids) != {r["id"] for r in rows}:
        raise ValueError("Incomplete training block")
    compressed(path, dict(signature=sig, rows=rows))
    print("Prepared", area, t, len(rows), flush=True)


def fit():
    train = []
    val = []
    for job in data.fit.batches():
        bundle = saved(cache(job))
        if bundle["signature"] != signature(job):
            raise ValueError("Changed training inputs")
        (val if job[0] == "calibration" else train).extend(bundle["rows"])
    ids = ({r["id"] for r in train}, {r["id"] for r in val})
    if ids != data.fit.sources() or ids[0] & ids[1]:
        raise ValueError("Invalid training split")
    x = np.concatenate([r["x"] for r in train if r["x"]])
    y = np.concatenate([r["target"] for r in train if r["x"]])
    w = np.concatenate(
        [np.full(len(r["x"]), max(1, len(r["x"])) ** -0.25) for r in train if r["x"]]
    ) * np.where(y, 3.0, 1.0)

    def partial(r):
        t, p = (np.asarray(r[k]).reshape(-1, 2, 2) for k in ("truth", "points"))
        a, b = t[:, 1] - t[:, 0], p[:, 1] - p[:, 0]
        cos = abs(a @ b.T) / np.maximum(
            1e-8, np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
        )
        return np.asarray(r["target"]) | (
            (tube_fraction(p, t).T >= 0.55)
            & (tube_fraction(t, p) >= 0.15)
            & (cos >= np.cos(np.deg2rad(15)))
        ).any(0)

    baselines = [measure(r["truth"], r["points"]) for r in val]
    trials = []
    heads = {}
    outcomes = [{} for _ in val]

    def evaluate(threshold, protect, probs):
        delta = np.zeros(4)
        lost = 0
        for r, b, p, memo in zip(val, baselines, probs, outcomes, strict=True):
            if not len(p):
                continue
            rejected = tuple(np.flatnonzero((p < threshold) & (np.asarray(r["x"])[:, 8] < protect)))
            if not rejected:
                continue
            if rejected not in memo:
                pts = [q for j, q in enumerate(r["points"]) if j not in rejected]
                out = measure(r["truth"], pts)
                h = len(out["matches"]) - len(b["matches"])
                memo[rejected] = (
                    np.array(
                        [
                            h,
                            len(pts) - len(r["points"]) - h,
                            len(out["whole"]) - len(b["whole"]),
                            out["coveredM"] - b["coveredM"],
                        ]
                    ),
                    len(set(b["matches"]) - set(out["matches"])),
                )
            d, missing = memo[rejected]
            delta += d
            lost += missing
        return delta.tolist(), lost

    for supervision in ("matched", "matched-or-partial"):
        labels = (
            y if supervision == "matched" else np.concatenate([partial(r) for r in train if r["x"]])
        )
        clf = HistGradientBoostingClassifier(
            max_iter=85,
            learning_rate=0.055,
            max_leaf_nodes=6,
            max_depth=3,
            min_samples_leaf=14,
            l2_regularization=6,
            early_stopping=False,
            random_state=3919,
        )
        with threadpool_limits(limits=3):
            clf.fit(x, labels, sample_weight=w / w.mean())
            head = export(clf)
            if not np.allclose(
                clf.predict_proba(x[::13])[:, 1],
                model.probabilities(x[::13], head, 1.01),
                atol=1e-6,
            ):
                raise ValueError("Probability export mismatch")
        heads[supervision] = head
        probs = [model.probabilities(np.asarray(r["x"]), head, 1.01) for r in val]
        for threshold in (
            0,
            0.02,
            0.03,
            0.04,
            0.055,
            0.07,
            0.09,
            0.11,
            0.14,
            0.18,
            0.22,
            0.27,
            0.33,
        ):
            for protect in (0.30, 0.65, 1.01):
                delta, lost = evaluate(threshold, protect, probs)
                trials.append(
                    dict(
                        supervision=supervision,
                        threshold=threshold,
                        protectPriorAt=protect,
                        delta=delta,
                        lostMarks=lost,
                    )
                )
    covered = sum(r["coveredM"] for r in baselines)
    eligible = [
        q
        for q in trials
        if q["lostMarks"] == 0
        and q["delta"][2] >= 0
        and q["delta"][3] >= -min(2.0, 0.005 * covered)
        and (q["delta"][1] <= -5 or not q["threshold"])
    ]
    choice = min(eligible, key=lambda q: (q["delta"][1], -q["delta"][3], q["threshold"]))
    head = heads[choice["supervision"]]
    save_arrays(model.WEIGHTS, **head)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.identity(),
            threshold=choice["threshold"],
            protectPriorAt=choice["protectPriorAt"],
            supervision=choice["supervision"],
        ),
    )
    atomic_json(
        OUT / "training.json",
        dict(
            trainingRoofs=len(train),
            validationRoofs=len(val),
            trainingValleys=len(y),
            matchedTrainingValleys=int(y.sum()),
            trainingIds=sorted(ids[0]),
            validationIds=sorted(ids[1]),
            parent=model.DIGEST(model.parent.CARD),
            trainer=model.DIGEST(__file__),
            choice=choice,
            policies=trials,
            deltaFields=["matches", "false", "full", "coveredM"],
        ),
    )
    print("Chosen", choice, "on", len(val), "validation roofs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(
            7, initializer=data.fit.layout.first.old.run.train.dev.init
        ) as pool:
            list(pool.map(prepare, data.fit.batches()))
