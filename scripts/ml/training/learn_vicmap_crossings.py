"""Learn which native crease can replace a competing roof line, using independent training roofs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import vicmap_fold_vectors as vectors
from .. import vicmap_junction_folds as junction
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import evaluate_vicmap_long_folds as ev
from . import mooroolbark_vicmap_corpus as corpus
from . import predict_vicmap_long_folds as previous
from . import rank_vicmap_fold_vectors as first
from . import recover_skipped_vicmap_folds as recovery
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from . import vicmap_fold_replay as replay
from .bench_roof_line_field import accumulated
from .fieldwork_native_fold_check import OUT, WORK

OPTIONS = {
    "one": (0.75, 1),
    "careful": (0.6, 2),
    "standard": (0.44, 3),
    "sensitive": (0.30, 4),
    "open": (0.20, 5),
}


def opportunities(a, base):
    """Compare each optical hypothesis with the competing geometry in the inherited graph."""
    n = int(a["count"])
    ps = a["paths"][:n]
    x = a["x"][:n]
    g = float(a["g"])
    if not n:
        return []
    # These are the four type probabilities, extent estimate, and six shape measurements in units().
    probs, extent = x[:, -11:-7], x[:, -7]
    location = {tuple(path.round(5).ravel()): i for i, path in enumerate(ps)}
    hypotheses = {}
    for name in ("strict", "span", "long"):
        for line in vectors.decode(ps, probs, extent, g, first.POLICIES[name]):
            key = tuple(np.array(line["points"]).ravel())
            if key not in hypotheses:
                hypotheses[key] = (line, name)
    inherited = old.native_lines(base)
    choices = []
    for key, (line, origin) in hypotheses.items():
        i = location[key]
        k = vectors.KINDS.index(line["kind"])
        length = np.linalg.norm(ps[i, 1] - ps[i, 0]) * g
        if length < 1.3:
            continue
        clashes = [j for j, other in enumerate(inherited) if junction.conflicts(ps[i], other, g)]
        if len(clashes) > 1:
            continue
        old_length = 0.0
        overlap = False
        side = [0.0] * 7
        if clashes:
            j = clashes[0]
            other = inherited[j]
            old_length = np.linalg.norm(other[1] - other[0]) * g
            overlap = junction.support.overlaps(ps[i], other, 0.48 / g)
            # Retain existing lines of the same type when two candidates describe the same fold.
            if overlap and base[j]["kind"] == line["kind"]:
                continue
            ang = (
                abs((ps[i, 1] - ps[i, 0]) @ (other[1] - other[0]))
                * g
                * g
                / max(1e-6, length * old_length)
            )
            side = [
                1.0,
                float(overlap),
                ang,
                old_length / 10,
                float(base[j].get("score", 0.5)),
                float(base[j]["kind"] == line["kind"]),
                length / max(1.0, old_length),
            ]
        support = (
            np.linalg.norm(ps[i, :, None] - inherited.reshape(-1, 2), axis=-1).min(1) * g
            if len(inherited)
            else np.full(2, 20.0)
        )
        features = np.r_[
            x[i],
            a["surface"],
            np.eye(3)[k],
            length / 12,
            line["score"],
            origin == "strict",
            origin == "span",
            np.sort(np.minimum(5, support)),
            side,
        ].astype("float32")
        choices.append(dict(line=line, clash=clashes[0] if clashes else -1, x=features))
    return choices


def prepared(job):
    mode, k, r = job
    cv2.setNumThreads(1)
    a = recovery.load(WORK / "additions" / mode / (r["id"] + ".npz"))
    if mode == "check" and (len(a["truth"]) or len(a["paths"]) != int(a["count"])):
        raise ValueError("Evaluation geometry in crossing inputs")
    base = json.loads(str(a["prior"])) if k.startswith("ch-") else previous.predict(r)["lines"]
    return dict(
        id=r["id"],
        role=k,
        g=float(a["g"]),
        chip=str(a["chip"]),
        base=base,
        choices=opportunities(a, base),
        truth=a["truth"],
        kinds=a["kinds"],
    )


def matches(data, lines):
    matched = {}
    g = data["g"]
    for k, kind in enumerate(vectors.KINDS, 1):
        refs = np.flatnonzero(data["kinds"] == k)
        marks = data["truth"][refs] * g
        indices = [i for i, line in enumerate(lines) if line["kind"] == kind]
        proposals = [(np.asarray(lines[i]["points"]) * g).tolist() for i in indices]
        for a, b in line_match_pairs(marks.tolist(), proposals):
            matched[indices[b]] = int(refs[a])
    return matched


def learn(dataset):
    xx, yy, ww = [], [], []
    positives = 0
    for data in dataset:
        base = data["base"]
        original = matches(data, base)
        g = data["g"]
        for q in data["choices"]:
            line = q["line"]
            got = matches(data, [line])
            new = got.get(0)
            lost = original.get(q["clash"])
            positive = new is not None and new not in original.values() and lost is None
            if not positive and not data["role"].startswith("ch-") and new is None and lost is None:
                marked_negative = [
                    (p * g).tolist()
                    for p, k in zip(data["truth"], data["kinds"], strict=True)
                    if k != 1 + vectors.KINDS.index(line["kind"])
                ]
                if not line_match_pairs(marked_negative, [(np.array(line["points"]) * g).tolist()]):
                    continue
            xx.append(q["x"])
            yy.append(int(positive))
            weight = (4.0 if not data["role"].startswith("ch-") else 1.0) * (
                5 if positive else (2.5 if lost is not None else 1.0)
            )
            ww.append(weight)
            positives += positive
    if not positives or len(set(yy)) != 2:
        raise ValueError("Insufficient supervision of crossing decisions")
    model = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=90,
        min_samples_leaf=9,
        l2_regularization=1.7,
        learning_rate=0.06,
        early_stopping=False,
        random_state=8064,
    ).fit(xx, yy, sample_weight=ww)
    ck = OUT / "crossing-weights.npz"
    np.savez_compressed(ck, **prior.export(model))
    return dict(
        examples=len(yy),
        beneficial=int(positives),
        localRoofs=sum(not r["role"].startswith("ch-") for r in dataset),
        surveyRoofs=sum(r["role"].startswith("ch-") for r in dataset),
        sha256=old.sha(ck),
    )


def margins(qs, weights):
    if not qs:
        return []
    logit = prior.endpoint_score(weights, np.stack([q["x"] for q in qs]))
    return 1 / (1 + np.exp(-np.clip(logit, -40, 40)))


def edit(data, confidence, option):
    base = data["base"]
    keep = set(range(len(base)))
    new = []
    threshold, limit = OPTIONS[option]
    for i in np.argsort(-np.asarray(confidence), kind="stable"):
        if confidence[i] < threshold or len(new) >= limit:
            break
        q = data["choices"][i]
        candidate = np.array(q["line"]["points"])
        if (q["clash"] >= 0 and q["clash"] not in keep) or any(
            junction.conflicts(candidate, np.asarray(z["points"]), data["g"]) for z in new
        ):
            continue
        keep.discard(q["clash"])
        new.append(
            dict(
                q["line"],
                source="learned local graph edit",
                editConfidence=round(float(confidence[i]), 5),
            )
        )
    return [base[j] for j in sorted(keep)] + new


def training(workers):
    groups = train.prepared()
    with ProcessPoolExecutor(workers) as pool:
        rank = list(
            pool.map(prepared, [("rank", k, r) for k, r in groups["rank"] + replay.roster()])
        )
        tune = list(pool.map(prepared, [("tune", k, r) for k, r in groups["tune"]]))
    stats = learn(rank)
    with np.load(OUT / "crossing-weights.npz") as source:
        weights = dict(source)
    domains = {}
    for q in tune:
        g = q["g"]
        complete = q["role"].startswith("ch-")
        ref = ev.refgroups(q["truth"], q["kinds"], g)
        negative = (q["truth"][q["kinds"] == 0] * g).tolist()
        confidence = margins(q["choices"], weights)
        batch = domains.setdefault("survey" if complete else "local", {})
        for arm in ["previous", *OPTIONS]:
            lines = q["base"] if arm == "previous" else edit(q, confidence, arm)
            stats_one = ev.markscores(ref, lines, g, complete, negative)[1]
            batch.setdefault(arm, []).append(stats_one)
    totals = {d: {k: accumulated(v) for k, v in rows.items()} for d, rows in domains.items()}

    def utility(k):
        vals = []
        for domain, weight in (("local", 0.55), ("survey", 0.45)):
            s, b = totals[domain][k], totals[domain]["previous"]
            vals.append(
                weight
                * (
                    (
                        s["matched"]
                        - b["matched"]
                        + 0.25 * (s["full"] - b["full"])
                        - 0.78 * (s["confirmedFalse"] - b["confirmedFalse"])
                        - 1.2 * (s["markedNonfoldHits"] - b["markedNonfoldHits"])
                    )
                    / max(1, b["marked"])
                    + (s["coveredM"] - b["coveredM"]) / max(1, b["markedM"])
                )
            )
        return sum(vals)

    selected = max(OPTIONS, key=utility)
    guarded = max(
        OPTIONS,
        key=lambda k: (
            -max(
                0,
                totals["survey"][k]["confirmedFalse"]
                - totals["survey"]["previous"]["confirmedFalse"],
            ),
            utility(k),
        ),
    )
    corpus.save(
        OUT / "crossing-policy.json",
        dict(
            selected=selected,
            guarded=guarded,
            options=OPTIONS,
            development=totals,
            training=stats,
            source=old.sha(Path(__file__)),
            first=old.sha(OUT / "seal.json"),
            fitRoofIds=sorted(r["id"] for r in rank),
            tuningRoofIds=sorted(r["id"] for r in tune),
        ),
    )
    print("Crossing decision", selected, guarded, stats, flush=True)


def frozen():
    return dict(
        drawings=OUT / "crossing-drawings.jsonl",
        policy=OUT / "crossing-policy.json",
        weights=OUT / "crossing-weights.npz",
        source=Path(__file__),
        first=OUT / "seal.json",
        candidates=WORK / "addition-pool.jsonl",
    )


def freeze(workers):
    groups = train.prepared()
    card = json.loads((OUT / "crossing-policy.json").read_bytes())
    if card["source"] != old.sha(Path(__file__)) or card["training"]["sha256"] != old.sha(
        OUT / "crossing-weights.npz"
    ):
        raise ValueError("Inconsistent crossing weights")
    seen = set(card["fitRoofIds"] + card["tuningRoofIds"])
    if seen & {r["id"] for _, r in groups["check"]}:
        raise ValueError("Training and check roofs overlap")
    with np.load(OUT / "crossing-weights.npz") as source:
        weights = dict(source)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(prepared, [("check", k, r) for k, r in groups["check"]]))
    out = []
    for q in data:
        confidence = margins(q["choices"], weights)
        for arm, key in (("crossing", "selected"), ("crossing-guarded", "guarded")):
            out.append(
                dict(
                    id=q["id"],
                    role=q["role"],
                    g=q["g"],
                    chip=q["chip"],
                    arm=arm,
                    lines=edit(q, confidence, card[key]),
                )
            )
    corpus.jsonl(OUT / "crossing-drawings.jsonl", out)
    corpus.save(OUT / "crossing-seal.json", {k: old.sha(p) for k, p in frozen().items()})
    print("Frozen crossing drawings", len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    training(args.workers)
    freeze(args.workers)
