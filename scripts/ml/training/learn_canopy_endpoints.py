"""Train a stay-or-extend decision and a within-roof endpoint ranker on distinct roofs."""

import argparse
import json
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from ..vicmap_canopy_endpoint import Wing, path
from . import canopy_endpoint_roofs as roster
from . import learn_photographed_eave as prior
from . import resolve_photographed_eave as previous

cases, old, OUT, WORK = roster.cases, roster.old, roster.OUT, roster.WORK
PHASE = dict(
    train="fit-photographed-edge",
    dev="dev-photographed-edge",
    original="independent-confirmation",
    fresh="new-photographed-eave",
)


def options(frame, lines, slot, end, cached=None):
    ops = frame.options(lines, slot, end, cached)
    if not ops:
        return []
    old_ops = [q for q in ops if "x" in q]
    prior.score_candidates(old_ops)
    previous.assign(old_ops)
    direct = [q for q in ops if "x" not in q]
    if direct:
        p = path(lines[slot]) * frame.g
        u = p[end] - p[1 - end]
        length = np.linalg.norm(u)
        crops = [frame.ridge_crop(p[end], u / length, length, q["distanceM"]) for q in direct]
        optical = prior.patches.scores(
            crops, prior.OUT / "optical-weights.npz", prior.optical_hash()
        )
        for q, (edge, ridge) in zip(direct, optical, strict=True):
            q.update(photoProbability=float(edge), ridgeProbability=float(ridge))
    for q in ops:
        q["wing"] = np.r_[
            q["wing"],
            q["ridgeProbability"],
            q["photoProbability"],
            q.get("geometryProbability", 0.0),
            q.get("pairedScore", 0.0),
        ]
    return ops


def record(key, group, frame, lines, slot, end, target, cached=None):
    start = path(lines[slot])[end]
    ops = options(frame, lines, slot, end, cached)
    return dict(
        key=key,
        group=group,
        start=start.tolist(),
        end=end,
        target=target.tolist(),
        startError=float(np.linalg.norm(target - start) * frame.g),
        options=[
            dict(
                tip=q["tip"],
                mode=q["mode"],
                d=q["distanceM"],
                wing=q["wing"],
                error=float(np.linalg.norm(np.asarray(q["tip"]) - target) * frame.g),
            )
            for q in ops
        ],
    )


def synthetic(role, r, split, cache):
    im, roof, g = old.fit.field.photo_roof(role, r)
    marked = old.fit.field.labels(role, r) if split in ("train", "dev") else r["internalLines"]
    phase = PHASE.get(split, PHASE["fresh"])
    archived = {(c["group"], c["key"]): c["candidates"] for c in cache}
    rows = []

    def add(key, group, picture, shape, lines, j, target):
        rows.append(
            record(
                key, group, Wing(picture, shape, g), lines, 0, j, target, archived.get((group, key))
            )
        )

    for key, group, picture, cut, lines, end, target in cases.stimuli(
        im, roof, g, marked, r["id"], role.startswith("ch-"), phase
    ):
        add(key, group, picture, cut, lines, end, target)
        if group not in ("beside", "covered") or split == "original":
            continue
        seed = old.trials.seed("registration/" + phase + "/" + key)
        if seed % 2 == 0:
            short = path(lines[0])
            delta = target - short[end]
            u = delta / np.linalg.norm(delta)
            rim = cases.stepped_outline(cut, short[end], u, delta, g)
            if rim.is_valid and rim.geom_type == "Polygon":
                capped = old.trials.canopy(
                    im, target, u, g, np.random.default_rng(seed + 1), group == "covered"
                )
                full = short.copy()
                full[end] = target
                add(
                    key,
                    "unshifted-stop",
                    capped,
                    rim,
                    [dict(kind="ridge", points=full.tolist())],
                    end,
                    target,
                )
        if seed % 3 != 0:
            rng = np.random.default_rng(seed)
            p = path(lines[0])
            u = p[end] - p[1 - end]
            shift = u / np.linalg.norm(u) * rng.choice([-1, 1]) * rng.uniform(0.28, 0.78) / g
            arr = np.asarray(picture)
            moved = cv2.warpAffine(
                arr,
                np.float64([[1, 0, shift[0]], [0, 1, shift[1]]]),
                arr.shape[1::-1],
                borderMode=cv2.BORDER_REFLECT,
            )
            add(key, "offset-eave", cases.Image.fromarray(moved), cut, lines, end, target + shift)
    return rows, im, roof, g, marked


def collect(job):
    role, r, split, cache = job
    cv2.setNumThreads(1)
    rows, im, roof, g, marked = synthetic(role, r, split, cache)
    if split in ("train", "dev"):
        clean = Wing(im, roof, g)
        if role != "ch-eave-fit":
            base = json.loads(str(old.fit.pack(role, r)["base"]))
            for i, line in enumerate(base):
                if line["kind"] != "ridge" or len(line["points"]) != 2:
                    continue
                p = path(line)
                for end in (0, 1):
                    target = old.trials.target_error(p * g, end, marked, g)
                    if target is None and not role.startswith("ch-"):
                        continue
                    c = record(
                        f"{r['id']}/natural/{i}/{end}",
                        "natural",
                        clean,
                        base,
                        i,
                        end,
                        target / g if target is not None else p[end],
                    )
                    if c["options"]:
                        rows.append(c)
        # Both genuine hip junctions and ridge-to-gable ends occur on the same photographic roofs.
        # Supervised folds construct truncated training examples only. Prediction takes model folds.
        choices = [
            (i, j)
            for i, m in enumerate(marked)
            if m["kind"] == "ridge"
            and len(m["points"]) == 2
            and np.linalg.norm(np.diff(path(m), axis=0)) * g >= 3.8
            for j in (0, 1)
        ]
        rng = np.random.default_rng(old.trials.seed("canopy-wing/" + r["id"]))
        for idx in rng.permutation(len(choices))[:4]:
            i, end = choices[idx]
            p = path(marked[i]).copy()
            true_tip = p[end].copy()
            u = p[end] - p[1 - end]
            size = np.linalg.norm(u)
            u /= size
            p[end] -= u * min(size * g * 0.33, rng.uniform(0.85, 3.9)) / g
            hide = rng.random() < 0.55
            picture = old.trials.canopy(im, p[end], u, g, rng, True) if hide else im
            f = Wing(picture, roof, g) if hide else clean
            stub = list(marked)
            stub[i] = dict(marked[i], points=p.tolist())
            for name, folds in (("short-wing", stub), ("intact-wing", marked)):
                c = record(f"{r['id']}/wing/{i}/{end}", name, f, folds, i, end, true_tip)
                if c["options"]:
                    rows.append(c)
    return dict(id=r["id"], g=g, data=rows)


def cache_key():
    return (
        prior.sha(Path(__file__).parents[1] / "vicmap_canopy_endpoint.py")[:10]
        + "-"
        + prior.sha(Path(__file__))[:10]
    )


def extra_training():
    parts = roster.known("enrollment.json")
    seen = [v for part in parts.values() for v in part] + roster.known(
        "confirmation/enrollment.json"
    )
    seen += old.read(cases.bound(cases.PARENT, "paired-end/exposed-end-controls.json"))[
        "photos"
    ] + old.read(OUT / "fresh-roofs.json")
    ids, chips = {r["id"] for r in seen}, {r["chip"] for r in seen}
    cells = {r["cell"] for r in parts["train"] if r["role"].startswith("ch-")}
    result = []
    for row in cases.corpus.records(cases.corpus.SURVEY / "train.jsonl"):
        if (
            row["spatialGroup"] in cells
            and row["id"] not in ids
            and row["image"]["sha256"] not in chips
            and old.roofs.sources.viable(row)
        ):
            if row["source"] != "Swiss roof survey":
                continue
            ids.add(row["id"])
            chips.add(row["image"]["sha256"])
            result.append(("ch-eave-fit", row))
    return result


def data(split):
    dest = WORK / cache_key() / (split + ".pkl")
    if dest.exists():
        with dest.open("rb") as f:
            return pickle.load(f)
    if split == "confirmation":
        ids = {r["id"] for r in roster.known("confirmation/enrollment.json")}
        group = [
            ("ch-eave-confirm", r)
            for r in cases.corpus.records(cases.corpus.SURVEY / "test.jsonl")
            if r["id"] in ids
        ]
        raw = {}
    else:
        group = cases.groups()[split]
        if split == "train":
            group = group + extra_training()
        raw = {r["id"]: r["data"] for r in prior.dataset(split)}
    args = [(k, r, split, raw.get(r["id"], [])) for k, r in group]
    with ProcessPoolExecutor(6) as workers:
        rows = list(workers.map(collect, args, chunksize=2))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(rows, f, protocol=5)
    tmp.replace(dest)
    print(
        split,
        len(rows),
        "roofs",
        sum(len(j["options"]) for r in rows for j in r["data"]),
        "candidates",
        flush=True,
    )
    return rows


def features(options):
    xs = np.stack([q["wing"] for q in options])
    # Rank each landing against the other distinct stations available on the same ray.
    # Replicas from adjacent eave fragments must not act as independent agreement.
    stations = np.unique(np.round(xs[:, 1], 1))
    relative = np.column_stack(
        (
            np.repeat(len(stations), len(xs)),
            xs[:, 1] - min(stations),
            max(stations) - xs[:, 1],
            xs[:, 1] - np.median(stations),
        )
    )
    flank = xs[:, [20, 21, 29, 30, 38, 39, 47, 48]]
    # The previous geometry classifier saw some of these training photos.
    # Exclude its in-sample predictions from the two new ranking heads.
    return np.column_stack([xs[:, :-2], relative, flank - flank.max(0)])


def fit_head(x, y, w, name):
    model = HistGradientBoostingClassifier(
        max_iter=190,
        max_leaf_nodes=15,
        max_depth=5,
        learning_rate=0.07,
        l2_regularization=5,
        min_samples_leaf=18,
        early_stopping=False,
        random_state=9043,
    )
    model.fit(x, y, sample_weight=w)
    weights = old.fit.trees.export(model)
    np.savez_compressed(OUT / (name + ".npz"), **weights)
    pred = old.fit.trees.endpoint_score(weights, x[::71])
    np.testing.assert_allclose(pred, model.decision_function(x[::71]), atol=1e-9)


def train():
    rows = data("train")
    x, usable, land, w = [], [], [], []
    counts = Counter()
    used = set()
    for r in rows:
        for c in r["data"]:
            ops = c["options"]
            if not ops:
                continue
            ex = features(ops)
            gain = np.asarray([c["startError"] - q["error"] for q in ops])
            errors = np.asarray([q["error"] for q in ops])
            # One head learns whether to pass the original stop. The other learns which
            # precise end is most accurate among genuinely continuing ridges.
            positive = (gain > 0.24) & (errors <= np.maximum(0.55, 0.45 * c["startError"]))
            target = (errors <= min(0.50, errors.min() + 0.23)) & (gain > 0.18)
            weight = {
                "natural": 3.0,
                "unshifted-stop": 1.7,
                "false-crease": 2.0,
                "intact-wing": 1.6,
            }.get(c["group"], 1.0)
            x.extend(ex)
            usable.extend(positive)
            land.extend(target)
            w.extend([weight / len(ops)] * len(ops))
            counts[c["group"]] += 1
            used.add(r["id"])
    x = np.stack(x)
    fit_head(x, np.array(usable), w, "continuation")
    fit_head(x, np.array(land), w, "landing")
    pairs = []
    for r in rows:
        twins = {c["key"]: c for c in r["data"] if c["group"] == "true-stop"}
        for c in r["data"]:
            if c["group"] not in ("covered", "beside") or not c["options"]:
                continue
            other = twins.get(c["key"])
            if not other or not other["options"]:
                continue
            a = features(c["options"])
            b = features(other["options"])
            for i, q in enumerate(c["options"]):
                if q["mode"] != "mapped" or q["error"] > 0.5:
                    continue
                j = next(
                    (
                        j
                        for j, t in enumerate(other["options"])
                        if t["mode"] == "mapped" and abs(t["d"] - q["d"]) < 0.025
                    ),
                    None,
                )
                if j is not None:
                    pairs.append((a[i], b[j]))
    # Learn what changes between the two pictures of the same ridge, where
    # the roof geometry offers precisely the same candidate to both examples.
    center = x.mean(0)
    scale = np.maximum(x.std(0), 0.025)

    def standardized(v):
        return np.clip((v - center) / scale, -5, 5)

    diffs = np.stack([standardized(a) - standardized(b) for a, b in pairs])
    all_x = np.vstack(
        [
            np.column_stack([standardized(x), np.ones(len(x))]),
            np.column_stack([diffs, np.zeros(len(diffs))]),
            np.column_stack([-diffs, np.zeros(len(diffs))]),
        ]
    )
    all_y = np.r_[usable, np.ones(len(diffs)), np.zeros(len(diffs))]
    linear = LogisticRegression(C=0.060, fit_intercept=False, max_iter=400)
    linear.fit(all_x, all_y, sample_weight=np.r_[w, np.full(2 * len(diffs), 3.0)])
    np.savez_compressed(OUT / "matched-pairs.npz", center=center, scale=scale, coef=linear.coef_[0])
    cases.corpus.save(
        OUT / "training.json",
        dict(
            roofs=sorted(used),
            eligible=len(rows),
            candidates=len(x),
            groups=dict(counts),
            validContinuation=int(sum(usable)),
            validLanding=int(sum(land)),
            parent=roster.PARENT.name,
            sources=cache_key(),
            matchedPairs=len(pairs),
            weights={
                k: prior.sha(OUT / (k + ".npz"))
                for k in ("continuation", "landing", "matched-pairs")
            },
        ),
    )
    print("Trained", len(x), len(used), dict(counts), flush=True)


@lru_cache(maxsize=1)
def heads():
    card = old.read(OUT / "training.json")
    if card["sources"] != cache_key():
        raise ValueError("Endpoint feature or training recipe changed")
    out = []
    for k in ("continuation", "landing"):
        if prior.sha(OUT / (k + ".npz")) != card["weights"][k]:
            raise ValueError("Endpoint selector weights changed")
        with np.load(OUT / (k + ".npz"), allow_pickle=False) as f:
            out.append(dict(f))
    return out


def scores(x):
    return tuple(
        1 / (1 + np.exp(-np.clip(old.fit.trees.endpoint_score(w, x), -30, 30))) for w in heads()
    )


@lru_cache(maxsize=1)
def paired_weights():
    if (
        prior.sha(OUT / "matched-pairs.npz")
        != old.read(OUT / "training.json")["weights"]["matched-pairs"]
    ):
        raise ValueError("Paired whole-roof comparator changed")
    with np.load(OUT / "matched-pairs.npz", allow_pickle=False) as f:
        return dict(f)


def paired_scores(x):
    w = paired_weights()
    scaled = np.clip((x - w["center"]) / w["scale"], -5, 5)
    logit = scaled @ w["coef"][:-1] + w["coef"][-1]
    return 1 / (1 + np.exp(-np.clip(logit, -30, 30)))


def rank(a, b, mix):
    return int(np.argmax((1 - mix) * a + mix * b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "dev"))
    if parser.parse_args().stage == "train":
        train()
    else:
        data("dev")
