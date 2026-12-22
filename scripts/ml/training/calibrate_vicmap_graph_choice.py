"""Learn which roof graph to use from geographically out-of-fold local and surveyed drawings."""

import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .. import vicmap_graph_choice as router
from .. import vicmap_long_folds as native
from .. import vicmap_optical_repairs as optics
from . import evaluate_vicmap_long_folds as ev
from . import evaluate_vicmap_optical_repairs as fix
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as train
from .audit_vicmap_long_folds import OUT, WORK, human_refs
from .bench_roof_line_field import accumulated
from .evaluate_vicmap_junction_folds import coverage_audit
from .fit_mooroolbark_vicmap import seed


def blind(job):
    role, uid, learner = job
    dev = role in ("fit", "earlier", "tune", "ch-tune")
    c = fix.joined(role, uid, labels=dev)
    orig = ev.load_case(fix.paths_for(role, uid)[0], labels=dev)
    n = len(orig["paths"])
    p, q = ev.predicted(c, learner)
    first = json.loads((OUT / "policy.json").read_bytes())["policy"]
    narrow = json.loads((OUT / "repair-policy.json").read_bytes())["policy"]
    g = c["g"]
    baseline = (
        corpus.WORK
        / ("calibration-swiss" if role.startswith("ch-") else "baseline")
        / (uid + ".json")
    )
    graphs = dict(
        swiss=json.loads(baseline.read_bytes())["lines"],
        bounded=optics.repair(c["prior"], c["paths"], p, q, g, narrow, c["route"]),
        wide=native.decode(c["prior"], c["paths"][:n], p[:n], q[:n], g, first, c["route"]),
    )
    result = dict(id=uid, role=role, features=router.descriptors(graphs, g).tolist(), g=g)
    if dev:
        ref = ev.refgroups(c["truth"], c["kinds"], g)
        neg = (c["truth"][c["kinds"] == 0] * g).tolist()
        result["scores"] = {
            a: ev.markscores(ref, ls, g, role == "ch-tune", neg)[1] for a, ls in graphs.items()
        }
    else:
        result["graphs"] = graphs
    return result


def value(m):
    return (
        m["matched"]
        + 0.75 * m["coveredM"] / 5
        + 0.12 * m["full"]
        - 0.75 * m["confirmedFalse"]
        - 0.6 * m["markedNonfoldHits"]
    ) / max(3, m["marked"])


def fit(rows, depth):
    x = [r["features"] for r in rows]
    y = [
        [
            np.clip(value(r["scores"][a]) - value(r["scores"]["swiss"]), -1.5, 1.5)
            for a in router.ARMS
        ]
        for r in rows
    ]
    # Equal total influence for the local roof cohort and the larger surveyed replay cohort.
    sizes = Counter(r["role"].startswith("ch-") for r in rows)
    weights = [1 / sizes[r["role"].startswith("ch-")] for r in rows]
    tree = (
        DecisionTreeRegressor(max_depth=depth, min_samples_leaf=8, random_state=831)
        .fit(x, y, sample_weight=weights)
        .tree_
    )
    return dict(
        left=tree.children_left.tolist(),
        right=tree.children_right.tolist(),
        feature=tree.feature.tolist(),
        threshold=tree.threshold.tolist(),
        advantages=tree.value[:, :, 0].tolist(),
    )


def calibrate():
    jobs = fix.metadata(("earlier", "fit", "ch-tune", "tune"))
    folds = ev.cross_splits()
    group = {
        r["id"]: (seed(r["spatialGroup"]) % 4 if k.startswith("ch-") else folds.get(r["id"], -1))
        for k, r in jobs
    }
    with ProcessPoolExecutor(6) as pool:
        rows = list(
            pool.map(
                blind,
                [
                    (
                        k,
                        r["id"],
                        "cross-" + str(folds[r["id"]]) if k in ("earlier", "fit") else "vicmap",
                    )
                    for k, r in jobs
                ],
            )
        )
    fitrows = [r for r in rows if r["role"] != "tune"]

    def aggregate(pred):
        groups = {}
        for r, a in zip(rows, pred, strict=True):
            domain = {"ch-tune": "survey", "tune": "localTuning"}.get(r["role"], "localCrossFit")
            groups.setdefault(domain, []).append(r["scores"][a])
        return {k: accumulated(z) for k, z in groups.items()}

    scores = {}
    for dep in [1, 2, 3]:
        trees = {i: fit([r for r in fitrows if group[r["id"]] != i], dep) for i in range(4)}
        final = fit(fitrows, dep)
        picks = [
            router.choose(final if r["role"] == "tune" else trees[group[r["id"]]], r["features"])
            for r in rows
        ]
        scores[str(dep)] = aggregate(picks)
    baseline = aggregate(["swiss"] * len(rows))

    def criterion(k):
        stats = scores[str(k)]
        budget = max(0, stats["survey"]["confirmedFalse"] - baseline["survey"]["confirmedFalse"])
        return (
            -budget,
            sum(
                w * value(stats[dom])
                for w, dom in [(0.54, "localCrossFit"), (0.18, "localTuning"), (0.28, "survey")]
            ),
            -k,
        )

    depth = max((1, 2, 3), key=criterion)
    corpus.save(
        OUT / "graph-choice-weights.json",
        dict(
            depth=depth,
            tree=fit(fitrows, depth),
            options=list(router.ARMS),
            source=old.sha(Path(router.__file__)),
            fitIds=sorted(r["id"] for r in fitrows),
            separateTuning=sorted(r["id"] for r in rows if r["role"] == "tune"),
            developmentScores=scores,
            swissDevelopment=baseline,
            spatialFolds=group,
        ),
    )
    print("Selected tree depth", depth, scores[str(depth)], flush=True)


def freeze():
    jobs = fix.metadata(("human", "check", "ch-check"))
    card = json.loads((OUT / "graph-choice-weights.json").read_bytes())
    if card["source"] != old.sha(Path(router.__file__)):
        raise ValueError("Graph feature code has changed")
    inputs = {r["id"]: r for _, r in jobs}
    held = set(inputs)
    if held & (set(card["fitIds"]) | set(card["separateTuning"])):
        raise ValueError("Graph chooser trained on an evaluation roof")
    sealed = []
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(blind, [(k, r["id"], "vicmap") for k, r in jobs]):
            a = router.choose(card["tree"], r["features"])
            row = inputs[r["id"]]
            chip = row["image"]["sha256"] if r["role"].startswith("ch-") else row["chipSha256"]
            sealed.append(
                dict(
                    role=r["role"],
                    id=r["id"],
                    g=r["g"],
                    chip=chip,
                    arm="graph-choice",
                    selected=a,
                    lines=r["graphs"][a],
                )
            )
    corpus.jsonl(OUT / "graph-drawings.jsonl", sealed)
    corpus.save(OUT / "graph-seal.json", {k: old.sha(p) for k, p in graph_files().items()})


def graph_files():
    return dict(
        heads=OUT / "training.json",
        wide=OUT / "seal.json",
        bounded=OUT / "repair-seal.json",
        candidates=WORK / "repair-candidates.jsonl",
        weights=OUT / "graph-choice-weights.json",
        predictions=OUT / "graph-drawings.jsonl",
        engine=Path(router.__file__),
        pipeline=Path(__file__),
    )


def judge():
    if json.loads((OUT / "graph-seal.json").read_bytes()) != {
        k: old.sha(p) for k, p in graph_files().items()
    }:
        raise ValueError("Frozen graph or weights have changed")
    rows = corpus.records(OUT / "graph-drawings.jsonl")
    held = {r["id"]: r for _, r in fix.metadata(("human", "check", "ch-check"))}
    survey = {
        r["id"]: r
        for r in corpus.records(corpus.SURVEY / "calibration.jsonl")
        if r["source"] == "Swiss roof survey"
    }
    refs = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    pools = {r["id"]: r["paths"] for r in corpus.records(WORK / "repair-candidates.jsonl")}
    stats, details, audit = {}, [], []
    for row in rows:
        uid, role, g = row["id"], row["role"], row["g"]
        meta = held[uid]
        chip = survey[uid]["image"]["sha256"] if role == "ch-check" else meta["chipSha256"]
        if chip != row["chip"]:
            raise ValueError("Wrong source for frozen drawing")
        neg = []
        if role == "human":
            truth = human_refs(meta, refs[uid])
            complete = refs[uid]["foldsComplete"]
        elif role == "check":
            labels = train.marks("check")[uid]
            truth = [t for t in labels if t["kind"] != "none"]
            neg = [(np.array(t["points"]) * g).tolist() for t in labels if t["kind"] == "none"]
            complete = False
        else:
            truth = [t for t in survey[uid]["internalLines"] if t["kind"] in native.KINDS]
            complete = True
        real = {
            k: [(np.array(t["points"]) * g).tolist() for t in truth if t["kind"] == k]
            for k in native.KINDS
        }
        types, total = ev.markscores(real, row["lines"], g, complete, neg)
        bucket = stats.setdefault(role, [])
        bucket.extend(types.values())
        bucket.append(dict(markedNonfoldHits=total["markedNonfoldHits"]))
        details.extend(
            dict(role=role, id=uid, arm="graph-choice", selected=row["selected"], kind=k, **m)
            for k, m in types.items()
        )
        if role == "human":
            audit += coverage_audit(uid, truth, row["lines"], pools[uid], g)
    scores = json.loads((OUT / "comparison.json").read_bytes())
    for role, v in stats.items():
        scores[role]["graph-choice"] = accumulated(v)
    corpus.save(OUT / "final-scores.json", scores)
    with (OUT / "graph-per-roof.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=details[0].keys())
        w.writeheader()
        w.writerows(details)
    history = json.loads((OUT / "repair-cohorts.json").read_bytes())
    states = {(r["id"], r["mark"]): r["state"] for r in audit}
    for r in history["records"]:
        r["graphChoice"] = states[r["id"], r["mark"]]
    history["graphCounts"] = {
        k: dict(Counter(r["graphChoice"] for r in history["records"] if r["group"] == k))
        for k in ("long", "selector")
    }
    corpus.save(OUT / "final-cohorts.json", history)
    print(
        "Frozen graph scores",
        {k: v["graph-choice"] for k, v in scores.items()},
        history["graphCounts"],
        flush=True,
    )


if __name__ == "__main__":
    calibrate()
    freeze()
    judge()
