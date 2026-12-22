"""Learn to keep, retype or add a Vicmap seam from independently surveyed training drawings."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import vicmap_fold_support as support
from .. import vicmap_seam_candidates as seams
from . import mooroolbark_vicmap_corpus as corpus
from .bench_roof_line_field import accumulated, scored
from .fit_mooroolbark_vicmap import agreed, head, seed
from .mooroolbark_vicmap_trial import survey_baseline, survey_image


def collect(job):
    row, card, role = job
    cv2.setNumThreads(1)
    g, uid = row["metresPerPixel"], row["id"]
    poly = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    if not poly.is_valid:
        return None
    im = survey_image(row)
    b = survey_baseline(
        row, im, poly, "calibration-swiss" if role == "validation" else "seam-training-swiss"
    )
    lines = support.predict(im, poly, g, b["lines"], b["attachments"], card)
    paths, features = seams.pool(im, poly, g, lines, b["attachments"], card)
    marks = [q for q in row["internalLines"] if q["kind"] in support.KINDS]
    truth = np.array([[q["points"][0], q["points"][-1]] for q in marks], float).reshape(-1, 2, 2)
    kinds = np.array([q["kind"] for q in marks])
    labels = []
    for p in paths:
        m = np.flatnonzero(agreed(p, truth, g))
        if len(m):
            m = min(
                m,
                key=lambda j: min(
                    np.linalg.norm(p - truth[j], axis=1).sum(),
                    np.linalg.norm(p - truth[j][::-1], axis=1).sum(),
                ),
            )
            labels.append(str(kinds[m]))
        else:
            labels.append("none")
    ref = {
        k: [(np.array(q["points"]) * g).tolist() for q in marks if q["kind"] == k]
        for k in support.KINDS
    }
    return dict(
        id=uid,
        x=features,
        labels=labels,
        paths=paths,
        reference=ref,
        g=g,
        lines=lines,
        original=b["lines"],
    )


def policy(drop, add, rename):
    return dict(drop=drop, add=add, rename=rename)


OPTIONS = {
    "anchor-only": policy(1.01, 0.65, 0.65),
    "conservative": policy(0.97, 0.76, 0.70),
    "supported": policy(0.90, 0.62, 0.66),
    "balanced": policy(0.82, 0.55, 0.62),
    "typed": policy(1.01, 0.52, 0.52),
    "strong-pruning": policy(0.74, 0.58, 0.62),
}


def evaluate(job):
    r, selector = job
    probs = support.probability(selector, r["x"]) if r["x"] is not None else []
    outputs = dict(swiss=r["original"], geometry=r["lines"])
    outputs.update(
        {
            k: seams.select(r["lines"], r["paths"], probs, selector["classes"], r["g"], p)
            for k, p in OPTIONS.items()
        }
    )
    result, cache = {}, {}
    for k, lines in outputs.items():
        key = json.dumps([(q["kind"], q["points"]) for q in lines])
        if key not in cache:
            cache[key] = accumulated(scored(r["reference"], lines, r["g"]).values())
        result[k] = cache[key]
    return r["id"], result


def fit():
    card = json.loads((corpus.REPORT / "geometry-weights.json").read_text())
    signed = corpus.records(corpus.SURVEY / "calibration.jsonl")
    allowed = set(card["validation"]["swissRoofs"])
    check = [r for r in signed if r["id"] in allowed]
    no_tiles = {r["spatialGroup"] for r in check}
    training = [
        r
        for r in corpus.records(corpus.SURVEY / "train.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] not in no_tiles
        and r["id"] not in set(card["train"]["swissRoofs"])
    ]
    chosen = []
    for fam in ("pitched", "mixed", "low"):
        group = sorted(
            (r for r in training if r["roofFamily"] == fam),
            key=lambda r: seed("optical/" + r["id"]),
        )
        chosen.extend(group[:75])
    with ProcessPoolExecutor(6) as pool:
        train = [
            r
            for r in pool.map(collect, [(r, card, "train") for r in chosen], chunksize=2)
            if r is not None
        ]
        validation = [
            r
            for r in pool.map(collect, [(r, card, "validation") for r in check], chunksize=2)
            if r is not None
        ]
    rows = [r for r in train if r["x"] is not None]
    x = np.concatenate([r["x"] for r in rows])
    labels = np.concatenate([r["labels"] for r in rows])
    w = np.concatenate([np.repeat(14 / max(5, len(r["labels"])), len(r["labels"])) for r in rows])
    selector = head(x, labels, w)
    if set(selector["classes"]) != {"ridge", "hip", "valley", "none"}:
        raise ValueError("Missing survey supervision for a fold class")
    with ProcessPoolExecutor(6) as pool:
        results = dict(pool.map(evaluate, [(r, selector) for r in validation], chunksize=3))
    tuning = set(card["policyCalibration"]["roofs"])

    def totals(ids):
        return {
            p: accumulated([results[uid][p] for uid in sorted(ids)])
            for p in ("swiss", "geometry", *OPTIONS)
        }

    first, second = totals(set(results) & tuning), totals(set(results) - tuning)

    def improved(selected, base):
        return (
            selected["missed"] <= base["missed"]
            and selected["false"] <= base["false"]
            and selected["coveredM"] >= base["coveredM"] - 0.005
        )

    def rank(name):
        s, b = first[name], first["swiss"]
        return (
            int(improved(s, b)),
            3 * (b["missed"] - s["missed"])
            + 2 * (b["false"] - s["false"])
            + (s["coveredM"] - b["coveredM"]) / 5,
        )

    selected = max(OPTIONS, key=rank)
    card.update(seamHead=selector, seamPolicy=OPTIONS[selected], seamPolicyName=selected)
    card["seamData"] = dict(
        swissFit=[r["id"] for r in train],
        fitWithLines=[r["id"] for r in rows],
        examples=dict(Counter(labels)),
        tuning=sorted(tuning & set(results)),
        confirmation=sorted(set(results) - tuning),
    )
    corpus.save(
        corpus.REPORT / "seam-calibration.json",
        dict(
            tuning=first,
            confirmation=second,
            selected=selected,
            allThreeOnConfirmation=improved(second[selected], second["swiss"]),
        ),
    )
    corpus.save(corpus.REPORT / "weights.json", card)
    print(
        selected,
        len(train),
        len(rows),
        dict(Counter(labels)),
        [
            (
                s,
                {
                    p: [d[p][k] for k in ("missed", "false", "coveredM")]
                    for p in ("swiss", "geometry", selected)
                },
            )
            for s, d in (("tuning", first), ("confirmation", second))
        ],
        flush=True,
    )


if __name__ == "__main__":
    fit()
