"""Choose continuity and overlap policies on fixed geographic validation, before either test replay."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import roof_line_continuity as model
from ..scene_training import atomic_json
from .continuity_cases import cases
from .measure_line_continuity import metrics
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs
from .train_line_continuity import WORK, load_weights


def rule(extend, bridge, deduplicate=True, node_only=False, safe=0.78, chain=False):
    return dict(
        extend=extend,
        bridge=bridge,
        deduplicate=deduplicate,
        nodeOnly=node_only,
        minSafe=safe,
        chainOnly=chain,
    )


# Every extension is checked again on the finished graph. A witnessed chain may
# replace ordinary endpoint processing only if it removes an existing duplicate.
OPTIONS = [rule(1, 1, False), rule(1, 1, safe=0.97)]
OPTIONS += [
    {**rule(1, t, True, True, s, True), "guard": "simpler"} for t, s in ((0.37, 0.55), (0.55, 0.78))
]
OPTIONS += [
    {**rule(t, 1, False), "guard": "noNew", "reconcile": bridge}
    for t, bridge in (
        (0.5, False),
        (0.73, False),
        (0.87, False),
        (0.5, 0.37),
        (0.73, 0.37),
        (0.87, 0.37),
        (0.73, 0.55),
    )
]
OPTIONS += [
    {**rule(t, 1, True, False, s), "guard": "noNew", "reconcile": bridge}
    for t, s, bridge in (
        (0.73, 0.78, False),
        (0.73, 0.90, False),
        (0.73, 0.97, 0.37),
        (0.87, 0.97, 0.37),
    )
]
OPTIONS += [
    {
        **rule(t, 1, True, False, safe),
        "guard": "noNew",
        "strongChain": True,
        "reconcile": 0.37,
        "maxGap": gap,
    }
    for t, safe, gap in (
        (0.5, 0.90, 0.32),
        (0.73, 0.90, 0.32),
        (0.73, 0.97, 0.32),
        (0.73, 0.90, 0.55),
        (0.73, 0.97, 0.55),
        (0.87, 0.97, 0.32),
        (0.87, 0.995, 0.32),
    )
]
OPTIONS += [
    {**rule(t, 1, False), "guard": "noNew", "strongChain": True, "reconcile": 0.37}
    for t in (0.73, 0.87)
]
FIELDS = (
    "matched",
    "wrong",
    "coveredM",
    "closePairs",
    "sameReference",
    "drawn",
    "markedM",
    "predictionM",
    "supportedPredictionM",
)


def area(job):
    import numpy as np

    cv2.setNumThreads(1)
    counts = np.zeros((2, len(OPTIONS), 3, len(FIELDS)))
    w = load_weights()
    ids = []
    for uid, photo, roof, g, truth, cls in cases(job):
        base = model.v11.predict(photo, roof, g)
        frame = model.Aerial(photo, roof, g)
        cache = {}
        ids.append(uid)
        for j, layer in enumerate([base, base["reviewCrests"]]):
            prepared = model.prepare_layer(frame, layer, w)
            for m, r in enumerate(OPTIONS):
                out = model.reconstruct(frame, layer, w, {k: r for k in model.KINDS}, prepared)
                for ix, k in enumerate(model.KINDS):
                    res, _ = metrics(truth, out["lines"], k, g, cls is None, cls, cache)
                    counts[j, m, ix] += [res[z] for z in FIELDS]
    print(job[0], len(ids), flush=True)
    return dict(job=job, ids=ids, counts=counts.tolist())


def calibrate(workers):
    import numpy as np

    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(area, jobs("validation")))
    fit = json.loads((WORK / "fit.json").read_bytes())
    train = set(fit["trainingIds"])
    valid = [
        ("Bern" if a["job"][1] == "bern" else "Christchurch", i) for a in areas for i in a["ids"]
    ]
    if len(set(valid)) != len(valid) or train & {i for region, i in valid if region == "Bern"}:
        raise ValueError("Overlapping physical training/validation roofs")
    atomic_json(WORK / "development-ids.json", sorted(set(valid) | {("Bern", k) for k in train}))
    total = sum(np.array(a["counts"]) for a in areas)
    policy = {}
    choices = {}
    count_card = {}
    for j, tier in enumerate(("automatic", "review")):
        policy[tier] = {}
        choices[tier] = {}
        count_card[tier] = {}
        for ik, k in enumerate(model.KINDS):
            c = total[j, :, ik]
            diff = c - c[0]
            # Constrain confirmed mistakes and matches while choosing among physically different
            # ways to finish lines. Tiny length losses may come from removing an offset duplicate.
            # In the human review layer a lost match must buy at least two fewer
            # confirmed errors and no decrease in length covered.
            matches_ok = diff[:, 0] >= 0
            if tier == "review":
                matches_ok |= (
                    (diff[:, 0] >= -0.005 * c[0, 0])
                    & (diff[:, 1] <= 2 * diff[:, 0])
                    & (diff[:, 2] >= 0)
                )
            allowed = (
                matches_ok
                & (diff[:, 1] <= 0)
                & (diff[:, 2] >= -0.002 * c[0, 6])
                & (diff[:, 3] <= 0)
                & (diff[:, 4] <= 0)
            )
            utility = 2 * diff[:, 0] - 1.5 * diff[:, 1] + 0.20 * diff[:, 2] - 0.45 * diff[:, 3]
            # On a numerical tie prefer the most constrained, independently witnessed
            # junction completion. The unchanged arm precedes broad untested edits.
            best = max(
                np.flatnonzero(allowed),
                key=lambda idx: (
                    utility[idx],
                    bool(OPTIONS[idx].get("reconcile") or OPTIONS[idx]["chainOnly"])
                    and k == "ridge",
                    -idx,
                ),
            )
            policy[tier][k] = OPTIONS[best]
            choices[tier][k] = int(best)
            count_card[tier][k] = c.round(4).tolist()
    p = WORK / "weights.npz"
    sha = digest(p)
    dest = model.REGISTRATION.with_name("direct-roof-continuity-v12-" + sha[:16] + ".npz")
    if not dest.exists():
        tmp = dest.with_suffix(".pending")
        tmp.write_bytes(p.read_bytes())
        os.replace(tmp, dest)
    if digest(dest) != sha:
        raise ValueError("Published weights differ from validation")
    card = dict(
        version="direct-roof-continuity-v12",
        weightsFile=dest.name,
        checkpointSha256=sha,
        parentRegistrationSha256=digest(model.v11.REGISTRATION),
        features=list(model.FEATURES),
        pairFeatures=list(model.PAIR_FEATURES),
        rankingFeatures=[*model.FEATURES, "seed_probability", "attached_ends"],
        sourceSha256=digest(Path(model.__file__)),
        training={k: v for k, v in fit.items() if k != "trainingIds"},
        pairTraining=json.loads((WORK / "pair-fit.json").read_bytes()),
        validation=dict(
            roofs=len(valid),
            areas=[a["job"] for a in areas],
            options=OPTIONS,
            indices=choices,
            fields=FIELDS,
            counts=count_card,
        ),
        **policy,
    )
    atomic_json(model.REGISTRATION, card)
    print("Selected policies", choices, flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    calibrate(ap.parse_args().workers)
