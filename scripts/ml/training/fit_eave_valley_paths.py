"""Fit on separate buildings and freeze a short list of missing paths before scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import eave_valley_paths as model
from .. import review_drainage_steps as baseline
from .. import roof_drainage_seams as seams
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..roof_skeleton_events import bounded_solver
from .audit_raised_valleys import ARCHIVE, REPORT, WORK
from .drainage_roof_samples import photographs
from .fit_drainage_seams import fit_tree
from .score_drainage_seams import FRESH, eave, inputs, refs, summary
from .score_stepped_roofs import drawn, stats
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table

OUT = REPORT / "missing-paths"
CONFIRM = "aarau"


def cached(split, uid):
    return WORK / split / "eave-paths" / (uid + ".npz")


def features(job):
    cv2.setNumThreads(1)
    split, row, checksum = job
    root = WORK / split
    uid, g = row["id"], row["g"]
    file = root / "graphs" / (uid + ".json")
    assert digest(file) == checksum
    bound = read(file)
    poly = eave(bound)
    im, views = photographs(ARCHIVE / "confirmation" if split == "replay84" else root, row)
    if (score_file := root / "scores" / (uid + ".json")).is_file():
        scored = read(score_file)
    else:
        scored = seams.score(
            *seams.features(im, poly, 2 * g, bound["graph"], views=views, factor=2)
        )
    graph = baseline.resolve(bound["graph"], poly, 2 * g, scored, seams.registered()[1]["policy"])
    with bounded_solver():
        opts, x = model.propose(im, poly, 2 * g, graph, views=views, factor=2)
    dest = cached(split, uid)
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest,
        x=x,
        paths=np.asarray([o["points"] for o in opts]).reshape(-1, 2, 2),
        anchors=[o["anchor"] for o in opts],
        baseline=np.asarray(drawn(graph)).reshape(-1, 2, 2),
    )
    return len(opts)


def prepare(split):
    rows = inputs(split)
    locked = read(REPORT / (split + "-baseline-seal.json"))
    with ProcessPoolExecutor(max_workers=5) as pool:
        counts = list(pool.map(features, [(split, r, locked[r["id"]]) for r in rows], chunksize=2))
    write(
        OUT / (split + "-inputs.json"),
        dict(
            roofs=len(rows),
            candidates=sum(counts),
            candidateRoofs=sum(n > 0 for n in counts),
            features={r["id"]: digest(cached(split, r["id"])) for r in rows},
        ),
    )


def load(split, uid, seal):
    f = cached(split, uid)
    assert digest(f) == seal["features"][uid]
    with np.load(f, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def training_targets(paths, marked, already, g):
    """Train only for matched, adequately placed paths absent from the baseline drawing."""
    refs_m = (np.asarray(marked) * g).tolist()
    assigned = {i for i, _ in line_match_pairs(refs_m, (already * 2 * g).tolist())}
    refs_m = [q for i, q in enumerate(refs_m) if i not in assigned]
    labels = []
    for p in paths * 2 * g:
        match = line_match_pairs(refs_m, [p])
        if not match:
            labels.append(0.0)
            continue
        ref = LineString(refs_m[match[0][0]])
        segment = LineString(p)
        labels.append(
            min(
                ref.intersection(segment.buffer(0.5, cap_style="flat")).length / ref.length,
                segment.intersection(ref.buffer(0.5, cap_style="flat")).length / segment.length,
            )
        )
    return np.asarray(labels)


def train():
    rows = inputs("fit")
    answers = refs("fit")
    seal = read(OUT / "fit-inputs.json")
    xx = []
    yy = []
    weights = []
    positives = 0
    pos_roofs = 0
    for row in rows:
        uid = row["id"]
        d = load("fit", uid, seal)
        if not len(d["x"]):
            continue
        y = training_targets(d["paths"], answers[uid]["valleys"], d["baseline"], row["g"])
        positives += int((y > 0).sum())
        pos_roofs += int((y > 0).any())
        xx.append(d["x"])
        yy.append(y)
        weights.append(np.full(len(y), 1 / np.sqrt(len(y))))
    x = np.concatenate(xx)
    y = np.concatenate(yy)
    w = np.concatenate(weights)
    good = y > 0
    for m in (good, ~good):
        w[m] *= len(w) / (2 * w[m].sum())
    w[good] *= 0.5 + y[good]
    fitted = fit_tree(x, good.astype(int), 1, w, depth=3)
    np.savez_compressed(model.WEIGHTS, **table(fitted, x, 3))
    write(
        OUT / "training.json",
        dict(
            roofs=len(rows),
            candidateRoofs=len(xx),
            examples=len(x),
            positiveExamples=positives,
            roofsWithPositive=pos_roofs,
            weights=digest(model.WEIGHTS),
        ),
    )


def predictions(split):
    rows = inputs(split)
    seal = read(OUT / (split + "-inputs.json"))
    with np.load(model.WEIGHTS, allow_pickle=False) as w:
        head = dict(w)
    results = {}
    for r in rows:
        uid = r["id"]
        d = load(split, uid, seal)
        paths = d["paths"].tolist()
        opts = [dict(points=p, anchor=int(a)) for p, a in zip(paths, d["anchors"], strict=True)]
        scores = model.rank(d["x"], head)
        results[uid] = dict(options=opts, scores=scores.tolist(), baseline=d["baseline"].tolist())
    return results


def trial(row, result, t):
    o = result["options"]
    sc = np.asarray(result["scores"])
    selected = model.selected(o, sc, t, 2 * row["g"])
    return [o[i]["points"] for i in selected]


def choose():
    split = "calibrate"
    rows = inputs(split)
    answers = refs(split)
    preds = predictions(split)
    thresholds = (0.40, 0.52, 0.60, 0.68, 0.74, 0.80, 0.84, 0.88, 0.92, 0.95, 0.97, 0.985, 1.01)
    measures = {t: [] for t in thresholds}
    before = []
    for row in rows:
        uid = row["id"]
        target = answers[uid]["valleys"]
        old = preds[uid]["baseline"]
        g = row["g"]
        before.append(stats(target, old, g))
        for t in thresholds:
            measures[t].append(stats(target, old + trial(row, preds[uid], t), g))
    base = summary(before)
    trials = {k: summary(v) for k, v in measures.items()}
    choice = []
    for t, res in trials.items():
        hit = base["missed"] - res["missed"]
        fp = res["false"] - base["false"]
        # Up to two human checks per roof. Favour additional matches, and keep
        # at least two matches for every three false suggestions on validation.
        if (hit >= 2 and hit / (hit + fp) >= 0.40) or t > 1:
            choice.append((hit - 0.32 * fp, hit, -fp, t))
    threshold = max(choice)[-1]
    safe = [
        t
        for t, res in trials.items()
        if res["false"] <= base["false"]
        and res["missed"] <= base["missed"] - 2
        and res["coveredM"] >= base["coveredM"]
    ]
    card = dict(
        version=model.VERSION,
        weights=digest(model.WEIGHTS),
        engine=digest(Path(model.__file__)),
        reviewThreshold=threshold,
        zeroExtraFalseThreshold=min(safe) if safe else None,
        independentTown=CONFIRM,
        independentTile="2645-1248",
    )
    write(model.WEIGHTS.with_suffix(".json"), card)
    write(OUT / "calibration.json", dict(baseline=base, thresholds=trials, card=card))


def freeze(split):
    card = read(model.WEIGHTS.with_suffix(".json"))
    assert card["weights"] == digest(model.WEIGHTS) and card["engine"] == digest(
        Path(model.__file__)
    )
    if split == CONFIRM:
        old = [r for s in ("fit", "calibrate", "replay84", *FRESH, "winterthur") for r in inputs(s)]
        assert {r["id"] for r in inputs(split)}.isdisjoint(r["id"] for r in old)
        assert {r["tile"] for r in inputs(split)}.isdisjoint(r["tile"] for r in old)
    result = predictions(split)
    strongest = sorted(
        ((max(r["scores"]), uid) for uid, r in result.items() if r["scores"]),
        reverse=True,
    )
    # Bound manual workload for a second, label-blind comparison. Only one
    # suggestion from a roof can consume one of the five slots per 100 roofs.
    budget = {uid for _, uid in strongest[: round(len(result) * 0.05)]}
    for row in inputs(split):
        r = result[row["id"]]
        r["review"] = trial(row, r, card["reviewThreshold"])
        r["fivePerHundred"] = (
            [r["options"][int(np.argmax(r["scores"]))]["points"]] if row["id"] in budget else []
        )
    path = WORK / split / "missing-path-predictions.json"
    write(path, result)
    write(
        OUT / (split + "-seal.json"),
        dict(
            predictions=digest(path),
            card=digest(model.WEIGHTS.with_suffix(".json")),
            inputs=digest(OUT / (split + "-inputs.json")),
        ),
    )


def grade(split):
    path = WORK / split / "missing-path-predictions.json"
    seal = read(OUT / (split + "-seal.json"))
    assert (
        seal["predictions"] == digest(path)
        and seal["card"] == digest(model.WEIGHTS.with_suffix(".json"))
        and seal["inputs"] == digest(OUT / (split + "-inputs.json"))
    )
    truth = refs(split)
    preds = read(path)
    rows = []
    for r in inputs(split):
        uid = r["id"]
        q = preds[uid]
        g = r["g"]
        marked = truth[uid]["valleys"]
        base = stats(marked, q["baseline"], g)
        review = stats(marked, q["baseline"] + q["review"], g)
        limited = stats(marked, q["baseline"] + q["fivePerHundred"], g)
        union = q["baseline"] + [o["points"] for o in q["options"]]
        available = len(
            line_match_pairs(
                (np.asarray(marked) * g).tolist(), [(np.array(p) * 2 * g).tolist() for p in union]
            )
        )
        rows.append(
            dict(
                id=uid,
                baseline=base,
                withReview=review,
                limitedReview=limited,
                limitedCount=len(q["fivePerHundred"]),
                reviewCount=len(q["review"]),
                options=len(q["options"]),
                newAvailable=available - base["matched"],
            )
        )
    write(OUT / (split + "-scores.json"), rows)
    write(
        OUT / (split + "-summary.json"),
        dict(
            roofs=len(rows),
            before=summary([r["baseline"] for r in rows]),
            includingSuggestions=summary([r["withReview"] for r in rows]),
            sentForReview=sum(r["reviewCount"] for r in rows),
            includingFivePerHundred=summary([r["limitedReview"] for r in rows]),
            limitedCount=sum(r["limitedCount"] for r in rows),
            candidateCount=sum(r["options"] for r in rows),
            additionalValleysWithCandidate=sum(r["newAvailable"] for r in rows),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("features", "train", "calibrate", "freeze", "grade"))
    p.add_argument("split", nargs="?")
    args = p.parse_args()
    if args.action == "features":
        prepare(args.split)
    elif args.action == "train":
        train()
    elif args.action == "calibrate":
        choose()
    elif args.action == "freeze":
        freeze(args.split)
    else:
        grade(args.split)
