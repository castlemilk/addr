"""Calibrate a recall-oriented, conflict-free drawing for human review on separate roofs."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import vicmap_junction_folds as junction
from . import evaluate_vicmap_long_folds as ev
from . import learn_vicmap_crossings as crossing
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from .bench_roof_line_field import accumulated
from .fieldwork_native_fold_check import OUT

OPTIONS = {
    f"{int(balance * 100)}-{limit}": (balance, limit)
    for balance in (0.0, 0.5, 0.85)
    for limit in (1, 3, 6)
}


def draw(q, confidence, option):
    if not q["base"]:
        return []
    balance, limit = OPTIONS[option]
    scores = [
        balance * c + (1 - balance) * a["line"]["score"]
        for a, c in zip(q["choices"], confidence, strict=True)
    ]
    keep = set(range(len(q["base"])))
    new = []
    for i in np.argsort(-np.array(scores), kind="stable"):
        if len(new) >= limit:
            break
        a = q["choices"][i]
        if a["line"]["score"] < 0.17 or (a["clash"] >= 0 and a["clash"] not in keep):
            continue
        path = np.asarray(a["line"]["points"])
        if any(junction.conflicts(path, np.array(line["points"]), q["g"]) for line in new):
            continue
        keep.discard(a["clash"])
        new.append(
            dict(
                a["line"],
                source="native review drawing",
                editConfidence=round(float(confidence[i]), 5),
            )
        )
    return [q["base"][j] for j in sorted(keep)] + new


def on_dev(job):
    q = crossing.prepared(job)
    with np.load(OUT / "crossing-weights.npz", allow_pickle=False) as weights:
        confidence = crossing.margins(q["choices"], weights)
    complete = q["role"].startswith("ch-")
    ref = ev.refgroups(q["truth"], q["kinds"], q["g"])
    negative = (q["truth"][q["kinds"] == 0] * q["g"]).tolist()
    old_hits = set(crossing.matches(q, q["base"]).values())
    lengths = np.linalg.norm(q["truth"][:, 1] - q["truth"][:, 0], axis=1) * q["g"]
    skipped = {
        i for i, n in enumerate(lengths) if n >= 1.1 and q["kinds"][i] > 0 and i not in old_hits
    }
    per = {}
    cache = {}
    for k in ["prior", *OPTIONS]:
        lines = q["base"] if k == "prior" else draw(q, confidence, k)
        signature = json.dumps(lines, sort_keys=True)
        if signature not in cache:
            matched = set(crossing.matches(q, lines).values())
            cache[signature] = dict(
                **ev.markscores(ref, lines, q["g"], complete, negative)[1],
                recovered=len(matched & skipped),
                lost=len(old_hits - matched),
                hardTotal=len(skipped),
            )
        per[k] = cache[signature]
    return "survey" if complete else "local", per


def files():
    return dict(
        drawings=OUT / "review-drawings.jsonl",
        policy=OUT / "review-policy.json",
        weights=OUT / "crossing-weights.npz",
        parent=OUT / "crossing-seal.json",
        source=Path(__file__),
    )


def run():
    groups = train.prepared()
    totals = {}
    with ProcessPoolExecutor(6) as pool:
        for domain, v in pool.map(on_dev, [("tune", k, r) for k, r in groups["tune"]]):
            for arm, s in v.items():
                totals.setdefault(domain, {}).setdefault(arm, []).append(s)
    scored = {d: {a: accumulated(v) for a, v in z.items()} for d, z in totals.items()}

    def value(arm):
        score = 0
        for d, weight in (("local", 0.55), ("survey", 0.45)):
            x, b = scored[d][arm], scored[d]["prior"]
            coverage = (x["coveredM"] - b["coveredM"]) / max(1, b["markedM"])
            score += weight * (
                (x["recovered"] - 0.85 * x["lost"]) / max(1, x["hardTotal"])
                + 0.40 * coverage
                - 0.12
                * (
                    x["confirmedFalse"]
                    - b["confirmedFalse"]
                    + x["markedNonfoldHits"]
                    - b["markedNonfoldHits"]
                )
                / max(1, b["marked"])
            )
        return score

    selected = max(OPTIONS, key=value)
    survey = scored["survey"]
    n_survey = sum(k.startswith("ch-") for k, _ in groups["tune"])
    eligible = [
        k
        for k in OPTIONS
        if survey[k]["confirmedFalse"] - survey["prior"]["confirmedFalse"] <= n_survey
    ]
    bounded = (
        max(eligible, key=value)
        if eligible
        else min(OPTIONS, key=lambda a: survey[a]["confirmedFalse"])
    )
    corpus.save(
        OUT / "review-policy.json",
        dict(
            selected=selected,
            bounded=bounded,
            development=scored,
            options=OPTIONS,
            use="Experimental review drawings. Reward additional previously missed folds and metres; penalise lost folds and false proposals.",
            baseWeights=old.sha(OUT / "crossing-weights.npz"),
            source=old.sha(Path(__file__)),
        ),
    )
    print("Calibrated review drawing", selected, bounded, flush=True)
    with np.load(OUT / "crossing-weights.npz", allow_pickle=False) as raw:
        weights = dict(raw)
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for q in pool.map(crossing.prepared, [("check", k, r) for k, r in groups["check"]]):
            confidence = crossing.margins(q["choices"], weights)
            for arm, option in [("review", selected), ("review-bounded", bounded)]:
                rows.append(
                    dict(
                        id=q["id"],
                        role=q["role"],
                        chip=q["chip"],
                        g=q["g"],
                        arm=arm,
                        lines=draw(q, confidence, option),
                    )
                )
    corpus.jsonl(OUT / "review-drawings.jsonl", rows)
    corpus.save(OUT / "review-seal.json", {k: old.sha(p) for k, p in files().items()})
    print("Frozen", len(groups["check"]), "review drawings", flush=True)


if __name__ == "__main__":
    run()
