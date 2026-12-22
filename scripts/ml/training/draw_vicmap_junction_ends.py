"""Calibrate junction policies away from the benchmark, then save final editable roof lines."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .. import vicmap_junction_ends as model
from . import evaluate_vicmap_fold_recovery as matching
from . import evaluate_vicmap_long_folds as ev
from . import fit_vicmap_junction_ends as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .bench_roof_line_field import accumulated
from .vicmap_junction_sources import OUT


def policy(optical, *, join=False, resolve=False, wider=False, limit=4, margin=1.0, complexity=0.4):
    return dict(
        optical=optical,
        join=join,
        resolve=resolve,
        wider=wider,
        limit=limit,
        margin=margin,
        complexity=complexity,
    )


POLICIES = {
    "cautious": policy(0.0, limit=2, margin=1.8),
    "evidence": policy(0.55),
    "evidence-wide": policy(0.65, wider=True, margin=1.6),
    "native": policy(0.55, resolve=True),
    "native-strong": policy(1.25, resolve=True),
    "meeting": policy(0.55, resolve=True, join=True),
    "meeting-strong": policy(1.25, resolve=True, join=True),
    "meeting-wide": policy(0.75, resolve=True, join=True, wider=True, limit=6),
}


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "training.json").read_bytes())
    path = OUT / "termination-weights.npz"
    if (
        card["weights"] != old.sha(path)
        or card["source"] != old.sha(Path(model.__file__))
        or card["trainer"] != old.sha(Path(fit.__file__))
        or card["enrollment"] != old.sha(OUT / "enrollment.json")
        or card["nativeLabels"] != old.sha(OUT / "native-fit-junctions.json")
    ):
        raise ValueError("Prediction model differs from fitted model")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def evidence(photo, roof, g, base, proposals):
    pairs = model.hypotheses(proposals, base, g)
    frame = model.Photo(photo, roof, g)
    x = frame.describe(
        [p["paths"] for p in pairs], [p["point"] for p in pairs], [p["kinds"] for p in pairs]
    )
    return pairs, model.probabilities(x, weights())


def inputs(k, r):
    cv2.setNumThreads(1)
    d = sources.load(r["id"])
    im, roof, g = train.photo_roof(k, r)
    if d["chip"] != first.chip(k, r) or d["role"] != k or d["g"] != g:
        raise ValueError("Drawing is attached to another roof or photograph")
    return d, im, roof, g


def grade(marks, lines, g, complete):
    valid = [q for q in marks if q["kind"] in model.KINDS]
    ref = {
        k: [(np.asarray(mark["points"]) * g).tolist() for mark in valid if mark["kind"] == k]
        for k in model.KINDS
    }
    neg = [(np.array(mark["points"]) * g).tolist() for mark in marks if mark["kind"] == "none"]
    m = ev.markscores(ref, lines, g, complete, neg)[1]
    matched = {i for i, row in matching.annotated(valid, lines, g).items() if row["matched"]}
    return m, matched


def dev(job):
    k, r = job
    d, im, roof, g = inputs(k, r)
    marks = train.labels(k, r)
    result = {}
    for base in ("vicmap", "swiss"):
        evidence_rows, ps = evidence(im, roof, g, d[base], d["proposals"])
        baseline, matched = grade(marks, d[base], g, k.startswith("ch-"))
        data = {"base": dict(baseline, gained=0, lost=0)}
        cache = {}
        for name, opt in POLICIES.items():
            drawn, _ = model.apply(d[base], evidence_rows, ps, g, opt)
            key = json.dumps(drawn, sort_keys=True)
            if key not in cache:
                m, selected = grade(marks, drawn, g, k.startswith("ch-"))
                cache[key] = dict(m, gained=len(selected - matched), lost=len(matched - selected))
            data[name] = cache[key]
        result[base] = data
    return "survey" if k.startswith("ch-") else "local", result


def calibrate():
    groups = sources.enroll()
    bins = {}
    with ProcessPoolExecutor(6) as pool:
        for domain, by_base in pool.map(dev, groups["tune"]):
            for base, by_arm in by_base.items():
                for arm, m in by_arm.items():
                    bins.setdefault(domain + "/" + base, {}).setdefault(arm, []).append(m)
    scores = {d: {a: accumulated(value) for a, value in arms.items()} for d, arms in bins.items()}

    def value(arm):
        score = 0.0
        for domain, weight in (
            ("local/vicmap", 0.42),
            ("local/swiss", 0.15),
            ("survey/vicmap", 0.27),
            ("survey/swiss", 0.16),
        ):
            m, b = scores[domain][arm], scores[domain]["base"]
            delta_false = m["confirmedFalse"] - b["confirmedFalse"]
            score += weight * (
                (
                    1.45 * m["gained"]
                    - 1.5 * m["lost"]
                    - 0.75 * delta_false
                    - 1.5 * (m["markedNonfoldHits"] - b["markedNonfoldHits"])
                    + 0.23 * (m["full"] - b["full"])
                )
                / max(1, m["marked"])
                + 0.68 * (m["coveredM"] - b["coveredM"]) / max(1, m["markedM"])
            )
        return score

    # The main arm resolves strict optical crossings. The conservative arm may leave a crossing alone.
    main = max((a for a in POLICIES if POLICIES[a]["resolve"]), key=value)
    careful = max((a for a in POLICIES if not POLICIES[a]["resolve"]), key=value)
    corpus.save(
        OUT / "policy.json",
        dict(
            primary=main,
            conservative=careful,
            options=POLICIES,
            utility={a: value(a) for a in POLICIES},
            development=scores,
            weights=old.sha(OUT / "termination-weights.npz"),
            runner=old.sha(Path(__file__)),
            tuneIds=sorted(r["id"] for _, r in groups["tune"]),
        ),
    )
    print("Development selected", main, careful, flush=True)


def policy_card():
    card = json.loads((OUT / "policy.json").read_bytes())
    if card["runner"] != old.sha(Path(__file__)) or card["weights"] != old.sha(
        OUT / "termination-weights.npz"
    ):
        raise ValueError("Unbound operating policy")
    return card


def one(job):
    k, r = job
    if "internalLines" in r:
        raise ValueError("Targets in blind prediction")
    card = policy_card()
    d, im, roof, g = inputs(k, r)
    rows = []
    for base in ("swiss", "vicmap"):
        pairs, ps = evidence(im, roof, g, d[base], d["proposals"])
        info = dict(id=r["id"], role=k, chip=d["chip"], g=g, base=base)
        rows.append(dict(info, arm=base, lines=d[base], edits=[]))
        for p in ("primary", "conservative"):
            opt = card["options"][card[p]]
            ls, edits = model.apply(d[base], pairs, ps, g, opt)
            rows.append(dict(info, arm=base + "-" + p, lines=ls, edits=edits))
    return rows


def signatures():
    return dict(
        drawings=OUT / "drawings.jsonl",
        training=OUT / "training.json",
        policy=OUT / "policy.json",
        weights=OUT / "termination-weights.npz",
        enrollment=OUT / "enrollment.json",
        native=OUT / "native-fit-junctions.json",
        model=Path(model.__file__),
        trainer=Path(fit.__file__),
        source=Path(sources.__file__),
        runner=Path(__file__),
    )


def freeze():
    check = sources.groups()["check"]
    card = policy_card()
    seen = set(card["tuneIds"]) | set(json.loads((OUT / "training.json").read_bytes())["roofIds"])
    if seen.intersection(r["id"] for _, r in check):
        raise ValueError("Training and confirmation overlap")
    with ProcessPoolExecutor(6) as pool:
        rows = [r for group in pool.map(one, check) for r in group]
    corpus.jsonl(OUT / "drawings.jsonl", rows)
    corpus.save(OUT / "seal.json", {k: old.sha(p) for k, p in signatures().items()})
    print("Frozen", len(check), "roofs", len(rows), "drawings", flush=True)


def predict(uid, base, mode):
    row = next((r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid), None)
    if row is None:
        raise ValueError("Unknown native Vicmap roof")
    first.make_maps([("predict", row)])
    d = sources.inference_inputs("predict", row)
    im, roof, g = train.photo_roof("predict", row)
    pairs, ps = evidence(im, roof, g, d[base], d["proposals"])
    card = policy_card()
    ls, edits = model.apply(d[base], pairs, ps, g, card["options"][card[mode]])
    return dict(
        id=uid,
        chip=d["chip"],
        g=g,
        coordinates="original Vicmap chip pixels",
        arm=base + "-" + mode,
        weights=card["weights"],
        lines=ls,
        edits=edits,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["calibrate", "freeze", "all", "predict"])
    p.add_argument("id", nargs="?")
    p.add_argument("--base", choices=["vicmap", "swiss"], default="vicmap")
    p.add_argument("--policy", choices=["primary", "conservative"], default="primary")
    args = p.parse_args()
    if args.mode in ("calibrate", "all"):
        calibrate()
    if args.mode in ("freeze", "all"):
        freeze()
    if args.mode == "predict":
        if not args.id:
            p.error("A native roof ID is required")
        print(json.dumps(predict(args.id, args.base, args.policy), allow_nan=False))
