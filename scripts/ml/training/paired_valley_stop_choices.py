"""Learn to choose between different lengths at the same photographed valley junction."""

import gzip
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from .. import paired_valley_junctions as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import reference_pairs
from .train_paired_valley_junctions import OUT, WORK, frozen_sample, initialise_runtime
from .train_wing_valley_spans import endpoint_gaps


def neighbours(p, i):
    direction = model.units(p[:, 1] - p[:, 0])
    # Keep the same direction and side of the same junction. Only the choice of
    # termination along the photographed crease is free to change.
    delta = p - p[i]
    n = direction[i, ::-1] * [-1, 1]
    return (
        (direction @ direction[i] > np.cos(np.radians(9)))
        & (np.linalg.norm(delta[:, 0], axis=1) <= 0.85)
        & (np.linalg.norm(delta[:, 1], axis=1) <= 3.25)
        & (np.abs(delta @ n).max(1) <= 0.45)
    )


def fit(roster):
    differences, weights, trace = [], [], []
    for r in roster["train"]:
        if not r["eligible"]:
            continue
        with frozen_sample("train", r) as d:
            p, x, ref, groups = (d[k] for k in ("paths", "x", "ref", "groups"))
        m, dist = reference_pairs(p, ref), endpoint_gaps(p, ref)
        rows = []
        for v in range(len(ref)):
            good = np.flatnonzero(m[:, v] & (dist[:, v] <= 0.50))
            bad = m[:, v] & (dist[:, v] >= 0.85) & (dist[:, v] <= 3.25)
            for i in good[np.argsort(dist[good, v], kind="stable")[:14]]:
                other = np.flatnonzero(
                    bad & neighbours(p, i) & (groups == groups[i]) & (abs(x[:, 1] - x[i, 1]) < 1e-5)
                )
                if len(other):
                    order = other[np.argsort(dist[other, v], kind="stable")]
                    for j in order[
                        np.unique(np.linspace(0, len(order) - 1, min(4, len(order)), dtype=int))
                    ]:
                        rows.append((i, j, v))
        if not rows:
            continue
        a, b, v = np.asarray(rows).T
        differences.extend(x[a] - x[b])
        weights.extend(np.full(len(rows), 1 / np.sqrt(len(rows))))
        trace.append(
            dict(
                id=r["id"],
                photo=r["photo"],
                tile=r["tile"],
                bank=r["sample"],
                proposals={int(i): p[i].tolist() for i in np.unique(np.r_[a, b])},
                marked={int(i): ref[i].tolist() for i in np.unique(v)},
                pairs=[
                    dict(
                        reference=int(vv),
                        closer=int(i),
                        further=int(j),
                        closerM=round(dist[i, vv], 3),
                        furtherM=round(dist[j, vv], 3),
                    )
                    for i, j, vv in rows
                ],
            )
        )
    dx = np.stack(differences)
    # No intercept. Reversing the order of a pair must reverse the preference.
    scale = np.sqrt(np.average(dx**2, axis=0, weights=weights)).clip(0.01)
    z = (dx / scale).clip(-6, 6)
    reg = LogisticRegression(C=0.08, fit_intercept=False, max_iter=600, random_state=22541)
    reg.fit(np.vstack([z, -z]), np.repeat([1, 0], len(dx)), sample_weight=np.tile(weights, 2))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "stop-preference.npz", scale=scale, coef=reg.coef_[0])
    path = OUT / "training-stop-pairs.json.gz"
    payload = dict(
        coordinates="metres in the original image frame, x right and y down",
        split="train",
        roofs=trace,
    )
    path.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0))
    return scale, reg.coef_[0], len(dx), len(trace)


def evaluate(roster, scale, coef):
    weights = model.registered()[1]
    totals = {}
    records = []
    for r in roster["calibration"]:
        if not r["sample"]:
            continue
        with frozen_sample("calibration", r) as d:
            p, x, groups, ref, base = (d[k] for k in ("paths", "x", "groups", "ref", "before"))
        refs = ref[~reference_pairs(base, ref).any(0)]
        score = model.confidence(x, weights)
        original = model.select(p, score, groups, 0)
        revised = []
        for i in original:
            choices = np.flatnonzero((groups == groups[i]) & neighbours(p, i))
            logits = np.clip((x[choices] - x[i]) / scale, -6, 6) @ coef
            best = np.argmax(logits)
            # Require at least 4:1 fitted preference over the original stop.
            revised.append(int(choices[best]) if logits[best] >= np.log(4) else i)
        bucket = "confirmation" if r["tile"] in ("2665-1258", "2666-1258") else "development"
        t = totals.setdefault(
            bucket,
            dict(
                roofs=0,
                proposed=0,
                changed=0,
                matchedBefore=0,
                matchedAfter=0,
                sameReferences=0,
                within50cmBefore=0,
                within50cmAfter=0,
                endpointErrorBeforeM=[],
                endpointErrorAfterM=[],
            ),
        )
        t["roofs"] += 1
        t["proposed"] += len(original)
        t["changed"] += sum(int(i != j) for i, j in zip(original, revised, strict=True))
        before = dict(line_match_pairs(refs.tolist(), p[original].tolist()))
        after = dict(line_match_pairs(refs.tolist(), p[revised].tolist()))
        t["matchedBefore"] += len(before)
        t["matchedAfter"] += len(after)
        if not before:
            continue
        dist = endpoint_gaps(p, refs)
        for v, line in before.items():
            a, b = original[line], revised[line]
            d0, d1 = dist[a, v], dist[b, v]
            t["sameReferences"] += int(v in after)
            t["within50cmBefore"] += int(d0 <= 0.5)
            t["within50cmAfter"] += int(d1 <= 0.5)
            t["endpointErrorBeforeM"].append(d0)
            t["endpointErrorAfterM"].append(d1)
            records.append(dict(id=r["id"], tile=r["tile"], split=bucket, beforeM=d0, afterM=d1))
    for t in totals.values():
        for k in ("endpointErrorBeforeM", "endpointErrorAfterM"):
            t[k] = round(float(np.mean(t[k])), 3) if len(t[k]) else None
    return totals, records


if __name__ == "__main__":
    initialise_runtime()
    roster = read(WORK / "roster.json")
    a, b, n, k = fit(roster)
    groups, results = evaluate(roster, a, b)
    write(
        OUT / "stop-preference.json",
        dict(
            trainingPairs=n,
            trainingRoofs=k,
            weights=digest(OUT / "stop-preference.npz"),
            corpus=digest(OUT / "training-stop-pairs.json.gz"),
            groups=groups,
            results=results,
            status="research",
            metric="Larger endpoint error averaged over originally matched valleys, metres",
        ),
    )
    print(n, k, groups, flush=True)
