"""Select on development buildings, freeze drawings without answers, and compare complete roofs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.affinity import scale

from .. import roof_drainage_seams as model
from .. import stepped_roof
from ..fieldwork_roof_outline import fits_eave
from ..small_roof_elbows import probabilities
from .audit_raised_valleys import ARCHIVE, REPORT, WORK
from .drainage_roof_samples import photographs
from .fit_drainage_seams import load
from .score_stepped_roofs import drawn, shell, stats
from .small_eave_returns import digest, metric, read, write
from .valley_span_metrics import measure

FRESH = ("burgdorf", "spiez", "fribourg")


def code():
    return dict(
        engine=digest(Path(model.__file__)),
        weights=digest(model.WEIGHTS),
        card=digest(model.CARD),
        eaveEngine=digest(Path(stepped_roof.__file__)),
        eaveWeights=digest(stepped_roof.WEIGHTS),
    )


def inputs(split):
    return read(WORK / split / "inputs.json")


def refs(split):
    folder = ARCHIVE / "confirmation" if split == "replay84" else WORK / split
    return read(folder / "answers.json")


def eave(bound):
    return scale(shell(bound), xfact=0.5, yfact=0.5, origin=(0, 0))


def prediction(job):
    cv2.setNumThreads(1)
    split, row, expected = job
    uid = row["id"]
    folder = WORK / split
    photos = ARCHIVE / "confirmation" if split == "replay84" else folder
    im, views = photographs(photos, row)
    f = folder / "graphs" / (uid + ".json")
    if digest(f) != expected:
        raise ValueError("The incumbent roof drawing changed")
    bound = read(f)
    roof = eave(bound)
    old = bound["graph"]
    g = 2 * row["g"]
    rows, x, geo = model.features(im, roof, g, old, views=views, factor=2)
    scores = model.score(rows, x, geo)
    source = folder / "scores" / (uid + ".json")
    write(source, scores)
    return uid


def optical_scores(split):
    prior = read(REPORT / (split + "-baseline-seal.json"))
    rows = inputs(split)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(prediction, [(split, r, prior[r["id"]]) for r in rows], chunksize=2))


def policies():
    dataset, _ = load("calibrate", "survey")
    heads, _ = model.registered()
    y = dataset["arr1"]
    s = probabilities(dataset["arr0"], heads["step"])
    v = probabilities(dataset["arr0"], heads["valley"])
    pool = []
    for t in (0.45, 0.55, 0.65, 0.75, 0.85, 0.92):
        for mv in (0.20, 0.32, 0.45):
            mask = (s >= t) & (v <= mv)
            counts = np.bincount(y[mask], minlength=3)
            if counts[1] <= 0.025 * np.sum(y == 1) and counts[2] / max(1, counts.sum()) >= 0.68:
                pool.append((int(counts[2]), -int(counts[1]), t, mv))
    best = max(pool, default=(0, 0, 0.95, 0.16))
    t, mv = best[-2:]
    base = dict(step=t, stepValleyMax=mv, stepSupportMax=0.65, maxStep=0.64)
    options = []
    for reject in (0.06, 0.14, 0.26, 0.39, 0.50):
        for restore in (0.55, 0.65, 0.73, 0.81, 0.90, 1.01):
            for minimum in (0.10, 0.28):
                options.append(dict(**base, reject=reject, restore=restore, valleyMin=minimum))
    return options


def summary(metrics):
    return {k: sum(v[k] for v in metrics) for k in metrics[0]}


def calibration():
    rows = inputs("calibrate")
    truth = refs("calibrate")
    policies_ = policies()
    all_stats = [[] for _ in policies_]
    baseline = []
    routeonly = []
    for r in rows:
        uid = r["id"]
        g = r["g"]
        f = WORK / "calibrate"
        bound = read(f / "graphs" / (uid + ".json"))
        graph = bound["graph"]
        roof = eave(bound)
        scores = read(f / "scores" / (uid + ".json"))
        target = truth[uid]["valleys"]
        base = stats(target, drawn(graph), g)
        baseline.append(base)
        guide = model.assemble(graph, roof, g * 2, {k: v[0] for k, v in scores.items()})
        routeonly.append(stats(target, drawn(guide), g))
        memo = {}
        for i, policy in enumerate(policies_):
            # Reuse identical drawings across grid points. The thresholds alone
            # determine which input edges change their classification.
            key = []
            for q, active in model.candidates(graph, g * 2):
                p, s, v = scores[q["id"]]
                if active:
                    key.append(
                        p < policy["reject"]
                        or (
                            s >= policy["step"]
                            and v <= policy["stepValleyMax"]
                            and p < policy["stepSupportMax"]
                        )
                    )
                else:
                    key.append(
                        p >= policy["restore"]
                        and v >= policy["valleyMin"]
                        and s <= policy["maxStep"]
                    )
            key = tuple(key)
            if key not in memo:
                changed = model.decide(graph, roof, 2 * g, scores, policy)
                if not fits_eave(changed, roof, 2 * g):
                    changed = graph
                memo[key] = stats(target, drawn(changed), g)
            all_stats[i].append(memo[key])
    base = summary(baseline)
    top = summary(routeonly)
    choices = []
    for i, x in enumerate(all_stats):
        m = summary(x)
        gain = base["missed"] - m["missed"]
        fp = m["false"] - base["false"]
        length = m["coveredM"] - base["coveredM"]
        # A change earns adoption on the whole validation set only if length and recall hold
        # and false positives do not rise. Prefer gains shared across both validation tiles.
        by_tile = []
        for tile in {r["tile"] for r in rows}:
            ids = [k for k, r in enumerate(rows) if r["tile"] == tile]
            first = summary([baseline[k] for k in ids])
            last = summary([x[k] for k in ids])
            by_tile.append(
                (
                    first["missed"] - last["missed"],
                    last["false"] - first["false"],
                    last["coveredM"] - first["coveredM"],
                )
            )
        guard = gain >= 0 and fp <= 0 and length >= -0.01
        cost = sum(max(0, -a) * 2 + max(0, b) * 1.5 + max(0, -c) * 0.12 for a, b, c in by_tile)
        value = 3.3 * gain - 2 * fp + 0.12 * length - cost
        choices.append((guard, value, -fp, gain, -i))
    idx = -max(choices)[-1]
    card = read(model.CARD)
    card["policy"] = policies_[idx]
    write(model.CARD, card)
    report = dict(
        roofs=len(rows),
        baseline=base,
        consolidation=top,
        selected=summary(all_stats[idx]),
        policy=card["policy"],
        candidatesTested=len(policies_),
        passedValidation=bool(max(choices)[0]),
    )
    write(REPORT / "calibration.json", report)
    print(report, flush=True)


def freeze(split):
    rows = inputs(split)
    folder = WORK / split
    prior = read(REPORT / (split + "-baseline-seal.json"))
    locked = code()
    if split in FRESH:
        seen = {r["id"] for s in ("fit", "calibrate", "replay84") for r in inputs(s)}
        places = {r["tile"] for s in ("fit", "calibrate", "replay84") for r in inputs(s)}
        assert not any(r["id"] in seen or r["tile"] in places for r in rows)
    results = {}
    for r in rows:
        uid = r["id"]
        g = 2 * r["g"]
        f = folder / "graphs" / (uid + ".json")
        assert digest(f) == prior[uid]
        b = read(f)
        roof = eave(b)
        graph = b["graph"]
        scores = read(folder / "scores" / (uid + ".json"))
        after = model.decide(graph, roof, g, scores, read(model.CARD)["policy"])
        role = model.decide(
            graph, roof, g, scores, read(model.CARD)["policy"] | {"assemble": False}
        )
        structural = model.assemble(graph, roof, g, {k: v[0] for k, v in scores.items()})
        assert after["roofFaces"] == graph["roofFaces"] and after["apexes"] == graph["apexes"]
        fallback = not fits_eave(after, roof, g)
        if fallback:
            after = graph
        results[uid] = dict(
            eaveSha256=hashlib.sha256(np.asarray(b["ring"], dtype="<f8").tobytes()).hexdigest(),
            before=drawn(graph),
            after=drawn(after),
            role=drawn(role),
            consolidation=drawn(structural),
            fallback=fallback,
            review=after.get("drainageReview", {}),
            runs=after.get("drainageRuns", {}),
        )
        if split == "replay84":
            write(folder / "after" / (uid + ".json"), after)
    assert code() == locked
    file = folder / "frozen.json"
    write(file, results)
    write(
        REPORT / (split + "-seal.json"),
        {**locked, "predictions": digest(file), "inputs": digest(folder / "inputs.json")},
    )


def grade(split):
    folder = WORK / split
    seal = read(REPORT / (split + "-seal.json"))
    file = folder / "frozen.json"
    assert seal == {**code(), "predictions": digest(file), "inputs": digest(folder / "inputs.json")}
    docs = read(file)
    answers = refs(split)
    rows = []
    for r in inputs(split):
        uid = r["id"]
        out = docs[uid]
        a = answers[uid]
        g = r["g"]
        bound = read(folder / "graphs" / (uid + ".json"))
        assert (
            out["eaveSha256"]
            == hashlib.sha256(np.asarray(bound["ring"], dtype="<f8").tobytes()).hexdigest()
        )
        record = {
            k: stats(a["valleys"], out[k], g) for k in ("before", "after", "role", "consolidation")
        }
        matched = []
        for k in ("before", "after"):
            q = measure(
                (np.array(a["valleys"]) * g).tolist(),
                [(np.array(p) * 2 * g).tolist() for p in out[k]],
            )
            matched.append(set(q["matches"]))
        rows.append(
            dict(
                id=uid,
                group=a["group"],
                gained=len(matched[1] - matched[0]),
                lost=len(matched[0] - matched[1]),
                eave=metric(shell(a), shell(bound), g),
                fallback=out["fallback"],
                **record,
            )
        )
    write(REPORT / (split + "-scores.json"), rows)
    total = {k: summary([r[k] for r in rows]) for k in ("before", "after", "role", "consolidation")}
    total.update(
        roofs=len(rows),
        paired=sum(r["pair"]["accepted"] for r in inputs(split)),
        eaveMatches=sum(r["eave"]["hits"] for r in rows),
        eaveMarked=sum(r["eave"]["marked"] for r in rows),
        gained=sum(r["gained"] for r in rows),
        lost=sum(r["lost"] for r in rows),
        geometryFallbacks=sum(r["fallback"] for r in rows),
    )
    write(REPORT / (split + "-summary.json"), total)
    print(split, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("scores", "calibrate", "freeze", "grade"))
    p.add_argument("split", nargs="?")
    args = p.parse_args()
    if args.action == "scores":
        optical_scores(args.split)
    elif args.action == "calibrate":
        calibration()
    elif args.action == "freeze":
        freeze(args.split)
    else:
        grade(args.split)
