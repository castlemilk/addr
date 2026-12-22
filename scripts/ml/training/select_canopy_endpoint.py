"""Use the structure of the whole roof to revisit both accepted and skipped ridge ends."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from . import learn_canopy_endpoints as learn
from . import resolve_photographed_eave as previous


def existing(ops):
    caps = [q for q in ops if "x" in q]
    if not caps:
        return None
    reg, rule = previous.policy()
    return previous.decision(previous.candidates(caps, reg), rule)


def incumbent_index(options, parent):
    if parent is None:
        return -1
    return next(
        (
            i
            for i, q in enumerate(options)
            if q["mode"] == parent["mode"]
            and np.linalg.norm(np.asarray(q["tip"]) - parent["tip"]) < 0.001
        ),
        -1,
    )


def photographed_anchor(ops, incumbent):
    if incumbent < 0 or ops[incumbent]["mode"] != "photographed":
        return False
    f = ops[incumbent]["wing"]
    # Removing an established, visibly registered eave needs a competing near
    # edge on both shoulders. Failure to see the ridge inside a crown is insufficient.
    return (
        f[17] >= 1.8
        and f[13] >= 0.75
        and f[14] - f[15] >= 0.085
        and f[-4] >= 0.80
        and not (f[21] < -0.055 and f[30] < -0.055)
    )


def blend(tree, paired, amount):
    return (1 - amount) * tree + amount * paired


def select_index(ops, scores, incumbent, rule):
    a, b = scores
    if photographed_anchor(ops, incumbent):
        return incumbent
    i = learn.rank(a, b, rule["landingWeight"])
    inside = ops[i]["mode"] in ("rim", "junction")
    threshold = (
        rule["inside"] if inside else rule["established"] if incumbent >= 0 else rule["outside"]
    )
    if a[i] < threshold:
        return -1
    if (
        incumbent >= 0
        and rule["registerPhoto"]
        and ops[incumbent]["mode"] == "photographed"
        and ops[i]["mode"] == "mapped"
        and abs(a[i] - a[incumbent]) <= 0.28
        and np.linalg.norm(np.asarray(ops[i]["tip"]) - ops[incumbent]["tip"]) * ops[i]["wing"][3]
        < 1.07
    ):
        return incumbent
    return i


def calibrate():
    rows = learn.data("dev")
    legacy = learn.prior.dataset("dev")
    learn.prior.score_all(legacy)
    previous.assign([q for r in legacy for c in r["data"] for q in c["candidates"]])
    incumbents = {
        (c["group"], c["key"]): existing(c["candidates"]) for r in legacy for c in r["data"]
    }
    events = [c for r in rows for c in r["data"] if c["options"]]
    xx = [learn.features(c["options"]) for c in events]
    matrix = np.vstack(xx)
    a, b = learn.scores(matrix)
    paired = learn.paired_scores(matrix)
    splits = np.cumsum([len(x) for x in xx])[:-1]
    bb = np.split(b, splits)
    groups = np.array([c["group"] for c in events])
    before = np.array([c["startError"] for c in events])
    ii = np.array(
        [incumbent_index(c["options"], incumbents.get((c["group"], c["key"]))) for c in events]
    )
    prior_errors = np.array(
        [
            c["options"][i]["error"] if i >= 0 else c["startError"]
            for c, i in zip(events, ii, strict=True)
        ]
    )
    pos = np.isin(groups, ["beside", "covered", "offset-eave", "short-wing"])
    physical = groups == "true-stop"
    fixed_image = groups == "unshifted-stop"
    flat = groups == "false-crease"
    actual = groups == "natural"
    intact = groups == "intact-wing"
    best = None
    threshold = np.r_[np.arange(0.08, 0.981, 0.035), 0.995, 1.01]
    protected = np.array(
        [photographed_anchor(c["options"], k) for c, k in zip(events, ii, strict=True)]
    )
    for mix, photo, amount in product((0.20, 0.55, 0.85), (False, True), (0.0, 0.35, 0.70, 1.0)):
        aa = np.split(blend(a, paired, amount), splits)
        no_gate = dict(landingWeight=mix, registerPhoto=photo, outside=0, inside=0, established=0)
        winners = np.array([learn.rank(x, y, mix) for x, y in zip(aa, bb, strict=True)])
        jj = [
            select_index(c["options"], (x, y), i, no_gate)
            for c, x, y, i in zip(events, aa, bb, ii, strict=True)
        ]
        conf = np.array([x[j] for x, j in zip(aa, winners, strict=True)])
        conf[protected] = 2.0
        inside = np.array(
            [
                c["options"][j]["mode"] in ("rim", "junction")
                for c, j in zip(events, winners, strict=True)
            ]
        )
        err = np.array([c["options"][j]["error"] for c, j in zip(events, jj, strict=True)])
        delta = before - err
        # Precompute additive results by decision type. This keeps calibration joint while
        # examining every stop, rather than hand-tuning a threshold on any failure photograph.
        tables = []
        for category in (inside, ~inside & (ii < 0), ~inside & (ii >= 0)):
            dims = []
            for t in threshold:
                m = category & (conf >= t)
                endpoint_gain = ((before > 0.5) & (err <= 0.5)).astype(int) - (
                    (before <= 0.5) & (err > 0.5)
                ).astype(int)
                benefit = (delta[pos & m] + endpoint_gain[pos & m]).sum() + 3 * delta[
                    actual & m
                ].sum()
                loss = (np.maximum(-delta[m & ~pos], 0.0)).sum()
                dims.append(
                    [
                        float(benefit - 2.5 * loss),
                        float((physical & m).sum()),
                        float((fixed_image & m).sum()),
                        float((flat & m).sum()),
                        float(delta[actual & m].sum()),
                        float((intact & m).sum()),
                    ]
                )
            tables.append(np.asarray(dims))
        tot = (
            tables[0][:, None, None, :] + tables[1][None, :, None, :] + tables[2][None, None, :, :]
        )
        safe = (
            (tot[..., 1] <= max(2, (physical & (ii >= 0)).sum() - 2))
            & (tot[..., 2] <= 2)
            & (tot[..., 3] <= 2)
            & (tot[..., 4] >= -0.08)
            & (tot[..., 5] <= 2)
        )
        value = tot[..., 0] - 5 * tot[..., 1] - 3 * tot[..., 2] - 4 * tot[..., 3] - 3 * tot[..., 5]
        aidx = np.unravel_index(np.argmax(np.where(safe, value, -np.inf)), value.shape)
        rule = dict(
            landingWeight=mix,
            pairedWeight=amount,
            registerPhoto=photo,
            inside=float(threshold[aidx[0]]),
            outside=float(threshold[aidx[1]]),
            established=float(threshold[aidx[2]]),
        )
        v = float(value[aidx])
        if safe[aidx] and (best is None or v > best[0]):
            chosen = conf >= np.where(
                inside, rule["inside"], np.where(ii >= 0, rule["established"], rule["outside"])
            )
            result = np.where(chosen, err, before)
            metrics = {}
            for k in sorted(set(groups)):
                g = groups == k
                metrics[k] = dict(
                    eligible=int(g.sum()),
                    previousMoves=int(((ii >= 0) & g).sum()),
                    nextMoves=int((chosen & g).sum()),
                    previousMisses=int((prior_errors[g] > 0.5).sum()),
                    nextMisses=int((result[g] > 0.5).sum()),
                    beforeError=float(prior_errors[g].sum()),
                    afterError=float(result[g].sum()),
                )
            best = (v, rule, metrics)
    if best is None:
        raise ValueError("No validation policy supports the real stops")
    score, rule, metrics = best
    learn.cases.corpus.save(
        learn.OUT / "selection.json",
        dict(
            rule=rule,
            score=score,
            groups=metrics,
            devRoofs=len(rows),
            model=learn.prior.sha(learn.OUT / "training.json"),
            selector=learn.prior.sha(Path(__file__)),
        ),
    )
    print("Validated", rule, metrics, flush=True)


@lru_cache(maxsize=1)
def policy():
    doc = learn.old.read(learn.OUT / "selection.json")
    if doc["model"] != learn.prior.sha(learn.OUT / "training.json") or doc[
        "selector"
    ] != learn.prior.sha(Path(__file__)):
        raise ValueError("Canopy model or selection changed")
    return doc["rule"]


def draw(im, roof, g, raw, check=None):
    f = learn.Wing(im, roof, g)
    legacy = learn.old.model.Frame(im, roof, g)
    lines = list(raw)
    edits = []
    rule = policy()
    for slot, line in enumerate(raw):
        if line["kind"] != "ridge" or len(line["points"]) != 2:
            continue
        for end in (0, 1):
            ops = learn.options(f, lines, slot, end)
            if not ops:
                continue
            old = learn.cases.old_choice(legacy, lines, slot, end)
            for q in ops:
                q["previousSupport"] = bool(old and abs(old["distanceM"] - q["projectedM"]) < 0.50)
            incumbent = incumbent_index(ops, existing(ops))
            a, b = learn.scores(learn.features(ops))
            a = blend(a, learn.paired_scores(learn.features(ops)), rule["pairedWeight"])
            i = select_index(ops, (a, b), incumbent, rule)
            if check is not None:
                i = check(f, lines[slot], end, ops, a, b, incumbent, i)
            if i < 0:
                continue
            q = ops[i]
            p = learn.path(lines[slot]).copy()
            p[end] = q["tip"]
            evidence = dict(
                end=end,
                previousTip=q["oldTip"],
                tip=q["tip"],
                status="inferred",
                basis=q["mode"],
                distanceM=q["distanceM"],
                continuationScore=float(a[i]),
                landingScore=float(b[i]),
                alternatives=len(ops),
            )
            if q.get("eavePixels"):
                evidence["eave"] = q["eavePixels"]
            lines[slot] = dict(
                lines[slot],
                points=p.round(6).tolist(),
                inferredEnds=[*lines[slot].get("inferredEnds", []), evidence],
            )
            edits.append(dict(slot=slot, **evidence))
    return lines, edits


if __name__ == "__main__":
    calibrate()
