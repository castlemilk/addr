"""Compare two landings on the same roof and refine an already supported end independently."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import learn_photographed_eave as trial

OUT = trial.OUT


def fit_pairs(rows):
    raw = []
    labels = []
    sample_weights = []
    pairs = []
    for r in rows:
        cases = r["data"]
        twins = {c["key"]: c for c in cases if c["group"] == "true-stop"}
        for c in cases:
            options = c["candidates"]
            for q in options:
                usable = c["beforeError"] - q["error"] > 0.2 and q["error"] < max(
                    0.62, 0.38 * c["beforeError"]
                )
                raw.append(q["x"])
                labels.append(float(usable))
                sample_weights.append(1 / max(1, len(options)))
                if c["group"] in ("beside", "covered") and usable and q["mode"] == "mapped":
                    other = twins.get(c["key"], {}).get("candidates", [])
                    twin = next(
                        (v for v in other if v["edge"] == q["edge"] and v["mode"] == "mapped"), None
                    )
                    if twin:
                        pairs.append((q["x"], twin["x"]))
    xs = np.stack(raw)
    center = xs.mean(0)
    scale = np.maximum(xs.std(0), 0.015)

    def feature(x):
        return np.clip((x - center) / scale, -5, 5)

    abs_x = np.column_stack([feature(xs), np.ones(len(xs))])
    contrasts = np.array([feature(a) - feature(b) for a, b in pairs])
    delta = np.column_stack([contrasts, np.zeros(len(contrasts))])
    X = np.vstack([abs_x, delta, -delta])
    Y = np.r_[labels, np.ones(len(delta)), np.zeros(len(delta))]
    w = np.r_[sample_weights, np.full(2 * len(delta), 3.0)]
    clf = LogisticRegression(C=0.035, fit_intercept=False, max_iter=350)
    clf.fit(X, Y, sample_weight=w)
    np.savez_compressed(OUT / "paired-weights.npz", center=center, scale=scale, coef=clf.coef_[0])
    return len(pairs)


@lru_cache(maxsize=1)
def weights():
    with np.load(OUT / "paired-weights.npz", allow_pickle=False) as w:
        return dict(w)


def assign(ops):
    if not ops:
        return
    w = weights()
    x = np.clip((np.stack([q["x"] for q in ops]) - w["center"]) / w["scale"], -5, 5)
    s = x @ w["coef"][:-1] + w["coef"][-1]
    for q, score in zip(ops, 1 / (1 + np.exp(-np.clip(s, -30, 30))), strict=True):
        q["pairedScore"] = float(score)


def registration_pairs(ops):
    by_edge = defaultdict(dict)
    for q in ops:
        by_edge[q["edge"]][q["mode"]] = q
    return [(p["mapped"], p["photographed"]) for p in by_edge.values() if len(p) == 2]


def visible_end(raw, photo, rule):
    # Estimating a more precise end for an existing crest is distinct from
    # deciding whether to introduce its continuation for the first time.
    return (
        photo["alignedFraction"] >= rule["fraction"]
        and photo["ridgeProbability"] >= rule["ridge"]
        and photo["newFlankContrast"] >= rule["strength"]
        and photo["newFlankContrast"] - raw["newFlankContrast"] >= rule["improvement"]
        and photo["newFlankContrast"] - photo["oldFlankContrast"] >= rule["improvement"]
    )


def registration_policy(dev):
    samples = []
    for r in dev:
        for c in r["data"]:
            pairs = [(a, b) for a, b in registration_pairs(c["candidates"]) if b["previousSupport"]]
            if pairs:
                incumbent = trial.choose(c["candidates"], trial.policy())
                previous_error = incumbent["error"] if incumbent else c["beforeError"]
                samples.append((c["group"], previous_error, pairs))
    options = []
    for fraction, ridge, level, gain in product(
        (0.60, 0.78), (0.60, 0.85), (0.055, 0.095, 0.15), (0.025, 0.055, 0.10)
    ):
        rule = dict(fraction=fraction, ridge=ridge, strength=level, improvement=gain)
        counts = Counter()
        for group, previous_error, pairs in samples:
            matches = [(a, b) for a, b in pairs if visible_end(a, b, rule)]
            if not matches:
                continue
            a, b = max(matches, key=lambda z: z[1]["newFlankContrast"])
            if group in ("offset-eave", "beside", "covered"):
                counts["registrations"] += 1
                counts["gainM"] += previous_error - b["error"]
                if group == "offset-eave":
                    counts["offsetGains"] += b["error"] < a["error"] - 0.10
            else:
                counts["falseExtensionM"] += max(0.0, b["error"] - previous_error)
        options.append(
            (
                counts["gainM"] - 3 * counts["falseExtensionM"],
                counts["offsetGains"],
                rule,
                dict(counts),
            )
        )
    score, _, rule, c = max(options, key=lambda v: (v[0], v[1]))
    return dict(rule=rule, score=score, validation=c)


def candidates(ops, registration):
    if not ops:
        return None, None, None
    main = trial.choose(ops, trial.policy())
    measured = [
        b
        for a, b in registration_pairs(ops)
        if b["previousSupport"] and visible_end(a, b, registration)
    ]
    refine = max(measured, key=lambda q: q["newFlankContrast"], default=None)
    # Evaluate independently whether to accept the macro-scale continuation.
    # Pick the mapped or photographed landing later, using the same exposed edge.
    ranked = max(ops, key=lambda q: q["pairedScore"])
    land = next(
        (
            b
            for a, b in registration_pairs(ops)
            if a["edge"] == ranked["edge"] and visible_end(a, b, registration)
        ),
        None,
    )
    if land is None:
        land = next(
            (p for p in ops if p["edge"] == ranked["edge"] and p["mode"] == "mapped"), ranked
        )
    extra = dict(land, pairedScore=ranked["pairedScore"])
    return main, refine, extra


def decision(choices, rule):
    main, refine, q = choices
    if refine is not None:
        return dict(refine, decision="photographed eave on an existing ridge")
    if main is not None:
        return dict(main, decision="ridge continuation filter")
    if q and (
        q["pairedScore"] >= rule["pair"]
        and q["ridgeProbability"] >= rule["crest"]
        and q["newFlankContrast"] - q["oldFlankContrast"] >= rule["margin"]
    ):
        return dict(q, decision="paired roof-end comparison")
    return None


def calibrate():
    train = trial.dataset("train")
    n = fit_pairs(train)
    del train
    dev = trial.dataset("dev")
    trial.score_all(dev)
    ops = [q for r in dev for c in r["data"] for q in c["candidates"]]
    assign(ops)
    registration = registration_policy(dev)
    events = [
        (c, candidates(c["candidates"], registration["rule"])) for r in dev for c in r["data"]
    ]
    choices = []
    for p, crest, margin in product(
        (0.50, 0.62, 0.74, 0.82, 0.90, 0.96, 1.1),
        (0.4, 0.77, 0.93, 0.98),
        (-0.035, 0.0, 0.04, 0.09),
    ):
        rule = dict(pair=p, crest=crest, margin=margin)
        sums = defaultdict(Counter)
        for c, prepared in events:
            q = decision(prepared, rule)
            s = sums[c["group"]]
            err = q["error"] if q else c["beforeError"]
            s["oldError"] += c["previousError"]
            s["error"] += err
            s["oldMoved"] += bool(c["previousShift"])
            s["moved"] += bool(q)
            s["miss"] += err > 0.5
            s["oldMiss"] += c["previousError"] > 0.5
            s["n"] += 1
        safe = (
            sums["true-stop"]["error"] <= 0.72 * sums["true-stop"]["oldError"]
            and sums["unshifted-stop"]["moved"] <= sums["unshifted-stop"]["oldMoved"] + 2
            and sums["false-crease"]["moved"] <= 0.04 * sums["false-crease"]["n"]
            and sums["natural"]["error"] <= sums["natural"]["oldError"] + 0.15
        )
        gain = sum(
            sums[k]["oldError"] - sums[k]["error"] for k in ("beside", "covered", "offset-eave")
        )
        loss = sum(sums[k]["error"] for k in ("true-stop", "unshifted-stop", "false-crease"))
        choices.append((safe, gain - 2.5 * loss, rule, dict(sums)))
    safe, gain, rule, stats = max(choices, key=lambda a: (a[0], a[1], a[2]["pair"]))
    card = dict(
        weights=trial.sha(OUT / "paired-weights.npz"),
        parent=trial.sha(OUT / "policy.json"),
        training=trial.sha(OUT / "training.json"),
        code=trial.sha(Path(__file__)),
        pairs=n,
        registration=registration,
        selection=rule,
        devRoofs=len(dev),
        safe=safe,
        utility=gain,
        dev=stats,
    )
    trial.old.corpus.save(OUT / "paired-policy.json", card)
    print("Paired ridge comparison", n, registration, rule, safe, stats, flush=True)


@lru_cache(maxsize=1)
def policy():
    p = trial.old.read(OUT / "paired-policy.json")
    if (
        p["weights"] != trial.sha(OUT / "paired-weights.npz")
        or p["parent"] != trial.sha(OUT / "policy.json")
        or p["code"] != trial.sha(Path(__file__))
    ):
        raise ValueError("Paired model changed")
    return p["registration"]["rule"], p["selection"]


def draw(im, roof, g, base):
    f = trial.model.Frame(im, roof, g)
    previous = trial.old.model.Frame(im, roof, g)
    footprint, rule = policy()
    lines = list(base)
    edits = []
    for i, line in enumerate(base):
        if line["kind"] != "ridge":
            continue
        for end in (0, 1):
            ops = f.proposals(lines, i, end)
            if not ops or len(edits) >= 2:
                continue
            earlier = trial.cases.old_choice(previous, lines, i, end)
            for q in ops:
                q["previousSupport"] = bool(
                    earlier and abs(earlier["distanceM"] - q["projectedM"]) < 0.5
                )
            trial.score_candidates(ops)
            assign(ops)
            move = decision(candidates(ops, footprint), rule)
            if move is None:
                continue
            p = trial.old.model.path(lines[i]).copy()
            p[end] = move["tip"]
            history = [
                *lines[i].get("inferredEnds", []),
                dict(
                    end=end,
                    previousTip=move["oldTip"],
                    status="inferred",
                    basis=move["decision"],
                    eave=move["eavePixels"],
                ),
            ]
            lines[i] = dict(lines[i], points=p.round(6).tolist(), inferredEnds=history)
            edits.append(dict(slot=i, **{k: v for k, v in move.items() if k not in ("patch", "x")}))
    return lines, edits


def measure(rows):
    trial.score_all(rows)
    footprint, rule = policy()
    totals = defaultdict(Counter)
    records = []
    for r in rows:
        for c in r["data"]:
            ops = c["candidates"]
            assign(ops)
            q = decision(candidates(ops, footprint), rule)
            err = q["error"] if q else c["beforeError"]
            olderr = c["previousError"]
            newshift = q["distanceM"] if q else 0.0
            d = totals[c["group"]]
            for k, v in dict(
                ends=1,
                beforeMisses=olderr > 0.5,
                afterMisses=err > 0.5,
                previousMoves=c["previousShift"] > 0,
                moves=bool(q),
                beforeErrorM=olderr,
                afterErrorM=err,
                candidateEnds=bool(ops),
                oracleWithinHalf=any(v["error"] <= 0.5 for v in ops),
                restored=olderr > 0.5 and err <= 0.5,
                lost=olderr <= 0.5 and err > 0.5,
            ).items():
                d[k] += v
            if c["group"] in ("beside", "covered", "offset-eave"):
                d["missingLengthM"] += c["beforeError"]
                d["previousRecoveredM"] += min(c["beforeError"], c["previousShift"])
                d["recoveredM"] += min(c["beforeError"], newshift)
            best = max(ops, key=lambda x: x["pairedScore"], default=None)
            records.append(
                dict(
                    id=r["id"],
                    case=c["key"],
                    group=c["group"],
                    start=c["start"],
                    target=c["target"],
                    previous=c["oldTip"],
                    after=q["tip"] if q else c["start"],
                    previousShift=c["previousShift"],
                    afterShift=newshift,
                    beforeError=olderr,
                    afterError=err,
                    available=len(ops),
                    evidence={k: v for k, v in q.items() if k not in ("patch", "x", "error")}
                    if q
                    else None,
                    bestCandidate={
                        k: best[k]
                        for k in (
                            "distanceM",
                            "pairedScore",
                            "geometryProbability",
                            "ridgeProbability",
                            "oldFlankContrast",
                            "newFlankContrast",
                        )
                    }
                    if best
                    else None,
                )
            )
    return {
        k: {
            n: round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v)
            for n, v in s.items()
        }
        for k, s in totals.items()
    }, records


if __name__ == "__main__":
    calibrate()
