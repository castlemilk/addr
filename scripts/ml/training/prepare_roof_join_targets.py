"""Export surveyed endpoint targets from development roofs for learning missing face divisions."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point

from ..scene_training import atomic_json
from . import fit_roof_crease_roles as fit
from .prepare_parallel_folds import compressed, saved


def training_status(record, x, card, heads):
    original = np.asarray(record["original"], int)
    key = "measured" if record["measured"] else "aerial"
    chosen = fit.model.decisions(
        original,
        fit.model.probabilities(x, heads),
        card["policy"][key],
        fit.model.eligible(x),
        record["closePairs"],
    )
    quality = np.asarray(record["match"][2]).reshape(len(record["length"][2]), len(original))
    typed = quality[:, chosen == fit.model.KINDS.index("valley")]
    valid = typed >= 0.5
    left, right = linear_sum_assignment(typed + valid * (max(typed.shape) + 1), maximize=True)
    assigned = {int(i) for i, j in zip(left, right, strict=True) if valid[i, j]}
    return [
        "drawn"
        if i in assigned
        else "boundary_available"
        if (row >= 0.5).any()
        else "missing_boundary"
        for i, row in enumerate(quality)
    ]


def endpoints(mark, index, truth, roof, g):
    output = []
    for pt in mark:
        nearby = sorted(
            {
                kind
                for kind in fit.model.KINDS
                for j, line in enumerate(truth[kind])
                if (kind != "valley" or j != index)
                and np.min(np.linalg.norm(np.asarray(line) - pt, axis=1)) * g <= 0.35
            }
        )
        output.append(
            dict(
                pixels=np.round(pt, 5).tolist(),
                outlineDistanceM=round(roof.boundary.distance(Point(pt)) * g, 4),
                incidentFoldEndsWithin035M=nearby,
            )
        )
    return output


def tile_targets(job):
    (area, t), batches = job
    card, heads = fit.model.registered()
    uid_modes = defaultdict(dict)
    source = fit.feature_signature()
    for i, ids in batches:
        path, meta = fit.cache_paths(area, t, i)
        doc = saved(meta)
        if doc["source"] != source or doc["arrays"] != fit.model.DIGEST(path):
            raise ValueError("Training fold evidence changed")
        if set(ids) != {r["id"] for r in doc["rows"]}:
            raise ValueError("Unexpected building in the development batch")
        with np.load(path, allow_pickle=False) as f:
            features = f["x"]
        offset = 0
        for r in doc["rows"]:
            size = len(r["original"])
            q = training_status(r, features[offset : offset + size], card, heads)
            uid_modes[r["id"]]["measured" if r["measured"] else "aerial"] = (q, r["length"][2])
            offset += size
        if offset != len(features):
            raise ValueError("Lost training features")
    base = fit.roster.prior.data.base(area, t)
    result = []
    for uid, im, roof, g, shift, tri in fit.layout.development_roofs(area, t, set(uid_modes)):
        sig = fit.layout.first.old.run.batch.fingerprint(im, roof, g)
        if base[uid]["input"] != sig:
            raise ValueError("Survey endpoints no longer register to the original photograph")
        truth = fit.layout.first.labels.swiss_lines(tri, g, shift)
        valleys = np.asarray(truth["valley"]).reshape(-1, 2, 2)
        lengths = np.linalg.norm(valleys[:, 1] - valleys[:, 0], axis=1) * g
        modes = uid_modes[uid]
        if set(modes) != {"measured", "aerial"} or any(
            not np.allclose(lengths, prior, atol=1e-5) for _, prior in modes.values()
        ):
            raise ValueError("Survey line order or length changed")
        branches = [
            dict(
                mark=j,
                endpoints=endpoints(mark, j, truth, roof, g),
                **{mode: qc[j] for mode, (qc, _) in modes.items()},
            )
            for j, mark in enumerate(valleys)
        ]
        result.append(
            dict(id=uid, area=area, tile=t, input=sig, metresPerPixel=g, valleys=branches)
        )
    if {r["id"] for r in result} != set(uid_modes):
        raise ValueError("Missing development roof")
    return result


def main():
    jobs = defaultdict(list)
    for area, t, i, ids in fit.batches():
        if area in fit.roster.TRAIN:
            jobs[area, t].append((i, ids))
    with ProcessPoolExecutor(4, initializer=fit.layout.first.old.run.train.dev.init) as pool:
        roofs = [r for block in pool.map(tile_targets, sorted(jobs.items())) for r in block]
    ids, validation = fit.sources()
    reserved = {r["id"] for r in saved(fit.OUT / "drawings.json.gz")}
    if (
        set(r["id"] for r in roofs) != ids
        or len(roofs) != len(ids)
        or ids & (validation | reserved)
    ):
        raise ValueError("Training or evaluation roof overlap")
    path = fit.OUT / "development-valley-targets.json.gz"
    compressed(path, roofs)
    summary = dict(
        buildings=len(roofs),
        markedValleys=sum(len(r["valleys"]) for r in roofs),
        byInput={
            m: dict(Counter(b[m] for r in roofs for b in r["valleys"]))
            for m in ("aerial", "measured")
        },
        checkpoint=fit.model.DIGEST(fit.model.CARD),
        targets=fit.model.DIGEST(path),
        endpointUnits="original image pixels, with outline distance in metres",
        purpose="Development supervision. The in-sample statuses use the training overlap rule.",
    )
    atomic_json(fit.OUT / "development-valley-targets.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
