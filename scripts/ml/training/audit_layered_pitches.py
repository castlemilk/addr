"""Separate the ability to rank a photo pair from the ability to draw it."""

import gzip
import json
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score

from . import evaluate_layered_pitches as study
from . import train_layered_pitches as fit
from .layered_pitch_sources import OUT, digest, read, write


def contrast():
    card, tree = study.model.weights()
    index = fit.BANK / "index.json"
    if digest(index) != card["index"]:
        raise ValueError("Candidate bank changed")
    records = read(index)["calibration"]
    truth = []
    data = {"native": [], "detail": []}
    for r in records:
        path = fit.BANK / (r["id"] + ".npz")
        if digest(path) != r["sha"]:
            raise ValueError("Changed bank")
        with np.load(path, allow_pickle=False) as arrays:
            truth.append(arrays["good"])
            for key, scores in data.items():
                scores.append(study.model.estimate(arrays["x"], arrays["y"], tree, key))
    result = dict(
        roofs=len(truth), examples=sum(map(len, truth)), eligible=sum(bool(t.any()) for t in truth)
    )
    for key, scores in data.items():
        result[key] = dict(
            meanPrecision=float(
                average_precision_score(np.concatenate(truth), np.concatenate(scores))
            )
        )
        for k in [1, 3, 6]:
            result[key]["top" + str(k)] = sum(
                bool(t[np.argsort(-s, kind="stable")[:k]].any())
                for t, s in zip(truth, scores, strict=True)
            )
    return result


def changes():
    path = OUT / "cases.jsonl.gz"
    if digest(path) != read(OUT / "comparison.json")["casesSha256"]:
        raise ValueError("Cases changed")
    counts = {}
    with gzip.open(path) as f:
        for c in map(json.loads, f):
            if not (c.get("layer") or c.get("nativeRoute")):
                continue
            key = c["batch"]
            group = counts.setdefault(key, Counter())
            if c.get("nativeRoute"):
                group["native"] += 1
            if c.get("layer"):
                group[c["layer"]["method"]] += 1
                if c["layer"].get("review"):
                    group["toReview"] += len(c["layer"]["review"])
                    group["affectedMarks"] += len(c["lost"])
                else:
                    group["matchedNew"] += len(c["recovered"])
            for field in ["misses", "false", "coveredM"]:
                group[field] += c["after"]["score"][field] - c["before"]["score"][field]
    return counts


def previews():
    """Check the risk of accepting the top pair on the post-score review list."""
    groups = {}
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        for c in map(json.loads, f):
            if not c.get("reserved") or not c.get("alternateLine"):
                continue
            reason = (
                "conflict" if any(m["reason"] == "face conflict" for m in c["gaps"]) else "ranking"
            )
            group = groups.setdefault(reason, Counter())
            observed = set(c["after"]["score"]["matchIndices"])
            refs = (np.asarray(c["reference"]) * c["g"]).tolist()
            p = np.array(c["alternateLine"]["points"]) * c["g"]
            pair = p[[[1, 0], [1, 2]]].tolist()
            matched = {i for i, _ in study.previous.judge.line_match_pairs(refs, pair)}
            group.update(
                dict(
                    roofs=1,
                    sides=len(pair),
                    missingHits=len(matched - observed),
                    alreadyDrawn=len(matched & observed),
                    unmatched=len(pair) - len(matched),
                )
            )
    return groups


def main():
    result = dict(pairRanking=contrast(), routes=changes(), unscoredPreviews=previews())
    write(OUT / "audit.json", result)
    print(result)


if __name__ == "__main__":
    main()
