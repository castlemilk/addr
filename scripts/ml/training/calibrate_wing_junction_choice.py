"""Fit junction selection on regional folds and calibrate complete roof drawings out of region."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import wing_junction_choice as choice
from .. import wing_valley_spans as old
from ..roof_line_field import _session
from . import fit_wing_valley_fusion as prior
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import splits
from .train_wing_junction_choice import WORK, labels

BANK = WORK / "calibration-features"


@cache
def reader():
    return _session(WORK / "selector.onnx", read(WORK / "training.json")["weights"])


def rows():
    with gzip.open(prior.WORK / "calibration.jsonl.gz", "rt") as f:
        return list(map(json.loads, f))


def extract(job):
    rec, row = job
    cv2.setNumThreads(1)
    _, g, _, _, views = photographed(row)
    path = BANK / (row["id"] + ".npz")
    with np.load(prior.BANK / path.name) as a:
        p, ids, x = a["p"], a["ids"].tolist(), a["x"]
    if not len(p):
        return
    shell = Polygon(rec["ring"], rec["holes"])
    q, xx, xxold = choice.inspect_pairs((shell, p, ids, x), rec["graph"], views, g, reader())
    active = {line["id"]: line["points"] for line in rec["graph"]["lines"]}
    existing = np.asarray([active[i] for i in ids]).reshape(-1, 2, 2) * g
    allq = np.concatenate([q, existing])
    expected = np.asarray(rec["valley"] + rec["shortValley"]).reshape(-1, 2, 2)
    y = labels(allq, expected)
    np.savez_compressed(
        path, x=np.concatenate([xx, xxold]), p=q, ids=np.array(ids, dtype=str), y=y[:, [6, 1, 0]]
    )


def prepare():
    BANK.mkdir(parents=True, exist_ok=True)
    src = prior.WORK / "calibration.jsonl.gz"
    if digest(src) != read(prior.WORK / "calibration-seal.json")["drawings"]:
        raise ValueError("Unregistered calibration source")
    rlist = rows()
    source = {r["id"]: r for r in splits()["calibration"]}
    # Photographic inputs pass to inference without reference geometry.
    jobs = [
        (
            r,
            {
                k: source[r["id"]][k]
                for k in ("id", "eave", "image", "registeredPhoto", "metresPerPixel")
            },
        )
        for r in rlist
    ]
    with ProcessPoolExecutor(7) as pool:
        for i, _ in enumerate(pool.map(extract, jobs, chunksize=2), 1):
            if i % 100 == 0:
                print("Calibration roofs", i, flush=True)
    write(
        WORK / "calibration-inputs.json",
        dict(
            photos=digest(src),
            weights=digest(WORK / "selector.onnx"),
            records={p.stem: digest(p) for p in sorted(BANK.glob("*.npz"))},
        ),
    )


def fit():
    from sklearn.ensemble import ExtraTreesRegressor

    rlist = rows()
    xs = []
    ys = []
    regions = []
    weights = []
    rng = np.random.default_rng(39016)
    roster = read(WORK / "calibration-inputs.json")["records"]
    for r in rlist:
        if r["id"] not in roster:
            continue
        file = BANK / (r["id"] + ".npz")
        if digest(file) != roster[r["id"]]:
            raise ValueError("Candidate features changed")
        with np.load(file) as pack:
            x, y, n = pack["x"], pack["y"], len(pack["p"])
        pos = np.flatnonzero(y[:, 0] > 0)
        neg = np.flatnonzero(y[:, 0] == 0)

        def sample(ix, n):
            return rng.choice(ix, min(len(ix), n), replace=False)

        # Include deceptively clear seams and competing genuine junctions on positive roofs.
        score = x[neg, 58:61].mean(1)
        hard = neg[np.argsort(-score, kind="stable")[:140]]
        ix = np.unique(
            np.r_[sample(pos, 110), sample(neg, 95), sample(hard, 85), np.arange(n, len(x))]
        )
        xs.append(x[ix])
        ys.append(y[ix])
        regions.extend([prior.region(r["region"])] * len(ix))
        weights.append(np.where(y[ix, 0] > 0, 2.6, 1) / np.sqrt(len(ix)))
    x, y, w, rr = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights), np.array(regions)
    for region in [*sorted(set(rr)), "release"]:
        keep = rr != region
        f = ExtraTreesRegressor(
            n_estimators=96,
            max_depth=12,
            min_samples_leaf=10,
            max_features=0.78,
            n_jobs=6,
            random_state=7236,
        )
        f.fit(x[keep], y[keep], sample_weight=w[keep])
        forest = arrays(f)
        np.testing.assert_allclose(old.estimates(x[:100], forest), f.predict(x[:100]), atol=1e-6)
        np.savez_compressed(WORK / ("fusion-" + region + ".npz"), **forest)
    write(
        WORK / "fusion-training.json",
        dict(
            regions=sorted(set(rr)),
            roofs=len(rlist),
            rows=len(x),
            matches=int(y[:, 0].sum()),
            weights=digest(WORK / "fusion-release.npz"),
            features=digest(WORK / "calibration-inputs.json"),
        ),
    )


@cache
def regional(name):
    with np.load(WORK / (name + ".npz")) as f:
        return dict(f)


def grid():
    return [
        dict(add=a, keep=k, withdraw=w)
        for a, k in [
            (2, 2),
            (0.8, 0.48),
            (0.68, 0.38),
            (0.56, 0.32),
            (0.48, 0.28),
            (0.4, 0.23),
            (0.33, 0.20),
            (0.27, 0.16),
            (0.24, 0.20),
            (0.21, 0.18),
            (0.18, 0.15),
            (0.14, 0.12),
            (0.34, 0.34),
            (0.45, 0.45),
            (0.55, 0.55),
            (0.42, 0.16),
            (0.55, 0.20),
            (0.28, 0.28),
        ]
        for w in (0, 0.032, 0.075, 0.13)
    ]


def eval_policy(r, options=None):
    from ..experiments.roof_benchmark.reviews import line_match_pairs
    from .valley_span_metrics import measure

    file = BANK / (r["id"] + ".npz")
    if not file.is_file():
        return None
    g = r["g"]
    graph = r["graph"]
    outline = Polygon(r["ring"], r["holes"])
    with np.load(prior.BANK / file.name) as f:
        inputs = (outline, f["p"], f["ids"].tolist(), f["x"])
    with np.load(file) as f:
        p, x = f["p"], f["x"]
    xx, prior_x = x[: len(p)], x[len(p) :]
    observed = (p, xx, prior_x)
    region = prior.region(r["region"])
    forest = regional("fusion-" + region)
    capture = "single" if r["views"] == 1 else "multiple"
    parent, _ = old.registered()
    # The released parent ranker saw these regions during its final fit. Use its
    # frozen, out-of-region offers here so calibration sees its actual failure modes.
    entries, old_prior = r["entries"], r["prior"]
    legacy = old.draw(
        graph, outline, g, entries, old_prior, parent["policy"][capture], parent["weights"]
    )
    rank = (
        *choice.junction_scores(xx, forest, regional("alignment-" + region)),
        choice.junction_scores(prior_x, forest)[0] if len(prior_x) else [],
    )
    refs = r["valley"]

    def getlines(d):
        return [q["points"] for q in d["lines"] if q["kind"] == "valley"]

    def key(q):
        return tuple(sorted(tuple(p) for p in q))

    base = getlines(legacy)
    initial = measure(refs, (np.asarray(base) * g).tolist())
    before = set(initial["matches"])
    base_paths = {key(q) for q in base}
    parent_paths = {key(q) for q in getlines(graph)}
    base_new = {i for i, q in enumerate(base) if key(q) not in parent_paths}
    old_matched = {j for _, j in line_match_pairs(refs, (np.asarray(base) * g).tolist())}
    result = []
    cache_ = {}
    for pol in grid() if options is None else options:
        d, _ = choice.selection(
            graph,
            inputs,
            g,
            observed,
            forest,
            dict(**pol, capture=capture),
            legacy=(legacy, old_prior),
            ranking=rank,
        )
        paths = getlines(d)
        keys = tuple(key(q) for q in paths)
        if keys not in cache_:
            metre = (np.asarray(paths) * g).tolist()
            m = measure(refs, metre)
            hit = set(m["matches"])
            assignment = {j for _, j in line_match_pairs(refs, metre)}
            new = {j for j, key_ in enumerate(keys) if key_ not in base_paths}
            cache_[keys] = [
                len(hit - before),
                len(before - hit),
                len(paths) - len(hit) - (len(base) - len(before)),
                m["coveredM"] - initial["coveredM"],
                len(m["precise"]) - len(initial["precise"]),
                len(new & assignment),
                len(new - assignment),
                len(m["whole"]) - len(initial["whole"]),
            ]
            if options is not None:
                offers = {j for j, key_ in enumerate(keys) if key_ not in parent_paths}
                cache_[keys].extend(
                    [
                        len(offers - assignment) - len(base_new - old_matched),
                        len(offers & assignment) - len(base_new & old_matched),
                    ]
                )
        result.append(cache_[keys])
    return dict(id=r["id"], region=r["region"], views=capture, positive=bool(refs), values=result)


def policy():
    import shutil

    roster = rows()
    source = read(prior.WORK / "calibration-seal.json")["stratumRoofs"]
    by_label = Counter(bool(r["valley"]) for r in roster)
    w = {k: source[str(k)] / v for k, v in by_label.items()}
    with ProcessPoolExecutor(7) as pool:
        records = [q for q in pool.map(eval_policy, roster, chunksize=3) if q]
    options = grid()
    best = {}
    assessment = {}
    for group in ("single", "multiple"):
        rr = [r for r in records if r["views"] == group]
        vals = np.array([r["values"] for r in rr])
        weighted = (vals * np.array([w[r["positive"]] for r in rr])[:, None, None]).sum(0)
        raw = vals.sum(0)

        # False-positive budgets refer to the earlier complete drawing. Also charge for
        # each *new* false valley so retiring a legacy mistake cannot subsidise a bad addition.
        def utility(j, weighted=weighted):
            won, lost, fp, metres, ends, correct, wrong, whole = weighted[j]
            return (
                4.5 * won
                - 6 * lost
                - 0.40 * fp
                + 0.46 * metres
                + 0.90 * ends
                + 0.60 * whole
                - 0.95 * wrong
            )

        safe = [
            j
            for j, (r, t) in enumerate(zip(raw, weighted, strict=True))
            if t[2] <= 0.01
            and r[2] <= 0
            and t[1] <= t[0] + 0.01
            and r[1] <= r[0]
            and t[3] >= -0.10
            and r[3] >= -0.10
        ]
        # A single-camera stratum can be too small for a safe uplift. In that case
        # minimize losses on calibration and keep policy opt-in for geographic transfer.
        if not safe:
            safe = list(range(len(options)))
        ix = max(safe, key=lambda j: (utility(j), -raw[j, 6], raw[j, 3], -j))
        best[group] = options[ix]
        assessment[group] = dict(
            roofs=len(rr),
            choice=ix,
            weighted=weighted.round(3).tolist(),
            raw=raw.round(3).tolist(),
            eligible=safe,
        )
        print(group, best[group], raw[ix], weighted[ix], flush=True)
    training = read(WORK / "training.json")
    card = dict(
        version=choice.VERSION,
        weights=training["weights"],
        fusion=read(WORK / "fusion-training.json")["weights"],
        policy=best,
        training=training,
        selectorTraining=read(WORK / "fusion-training.json"),
        alignment=read(WORK / "alignment-training.json")["weights"],
        alignmentTraining=read(WORK / "alignment-training.json"),
        calibration=dict(
            roofs=len(roster),
            populationWeights={str(k): v for k, v in w.items()},
            features=digest(WORK / "calibration-inputs.json"),
            options=options,
            metrics=[
                "won",
                "lost",
                "netFalse",
                "coveredM",
                "bothEnds",
                "newMatched",
                "newFalse",
                "whole",
            ],
            assessment=assessment,
        ),
    )
    write(WORK / "selected.json", card)
    shutil.copyfile(WORK / "selector.onnx", choice.MODEL.with_suffix(".onnx"))
    shutil.copyfile(WORK / "fusion-release.npz", choice.MODEL.with_suffix(".npz"))
    shutil.copyfile(
        WORK / "alignment-release.npz", choice.MODEL.with_name(choice.MODEL.name + "-alignment.npz")
    )
    shutil.copyfile(WORK / "selected.json", choice.MODEL.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "fit", "policy"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "fit":
        fit()
    else:
        policy()
