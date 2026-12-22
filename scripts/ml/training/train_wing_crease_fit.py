"""Fit junction stops at boundaries between pitched faces on separate survey regions."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.affinity import scale
from sklearn.ensemble import ExtraTreesRegressor

from .. import wing_crease_agreement as agreement
from .. import wing_crease_fit as model
from .. import wing_junction_choice as junctions
from . import calibrate_wing_junction_choice as cal
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import splits
from .train_wing_junction_choice import WORK, labels, variants


def example(job):
    row, r = job
    cv2.setNumThreads(1)
    ref = np.asarray(r["valley"] + r["shortValley"]).reshape(-1, 2, 2)
    file = cal.BANK / (r["id"] + ".npz")
    if not len(ref) or not file.exists():
        return None
    roof, g, _, _, views = photographed(row)
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    readers = [model.frame(v) for v in views]
    with np.load(file) as f:
        natural = f["p"]
    y, grp = labels(natural, ref, groups=True)
    rng = np.random.default_rng(sum(r["id"].encode()) * 1361)
    result = []
    for j, t in enumerate(ref):
        cand = np.flatnonzero(grp == j)
        seeds = [t]
        for mask in (y[:, 1] > 0.5, (y[:, 1] <= 0.5) & (y[:, 1] > 0.03), y[:, 1] <= 0.03):
            ix = cand[mask[cand]]
            if len(ix):
                seeds.append(natural[rng.choice(ix)])
        extra = variants(t[None], rng, 6)
        seeds.extend(extra[labels(extra, t[None])[:, 0] > 0][:2])
        u = junctions.axes(t[None])[0][0]
        n = u[::-1] * [-1, 1]
        length = np.linalg.norm(t[1] - t[0])
        for turn in (-1, 1):
            rad = np.deg2rad(rng.uniform(4, 15)) * turn
            rot = np.cos(rad) * u + np.sin(rad) * n
            for side in (0, 1):
                dq = t.copy()
                dq[side] = t[1 - side] + (-1 if side == 0 else 1) * rot * (
                    length - rng.uniform(0.12, min(1.1, 0.3 * length))
                )
                seeds.append(dq)
        for p in seeds:
            opts, x = model.alternatives(p, readers, shape)
            if not len(opts) or not np.allclose(opts[0], p):
                continue
            angle = np.degrees(
                np.arccos(
                    np.abs(junctions.axes(opts)[0] @ junctions.axes(t[None])[0][0]).clip(0, 1)
                )
            )
            gap = np.minimum(
                np.linalg.norm(opts - t, axis=2).max(1),
                np.linalg.norm(opts - t[::-1], axis=2).max(1),
            )
            match = reference_pairs(opts, t[None]).ravel()
            target = np.column_stack(
                [
                    (angle[0] - angle).clip(-18, 18) / 10,
                    (gap[0] - gap).clip(-1.6, 1.6),
                    match.astype(float) - float(match[0]),
                ]
            )
            result.append((x, target, angle, gap, match, opts))
    return cal.prior.region(r["region"]), result


def train():
    data = {r["id"]: r for r in splits()["calibration"]}
    jobs = [(data[r["id"]], r) for r in cal.rows() if r["valley"] or r["shortValley"]]
    with ProcessPoolExecutor(7) as pool:
        collected = [r for r in pool.map(example, jobs, chunksize=2) if r and r[1]]
    groups = [(reg, x) for reg, roofs in collected for x in roofs]
    x = np.concatenate([q[0] for _, q in groups])
    y = np.concatenate([q[1] for _, q in groups])
    w = np.concatenate([np.full(len(q[0]), 1 / np.sqrt(len(q[0]))) for _, q in groups])
    regions = np.concatenate([np.full(len(q[0]), reg) for reg, q in groups])
    thresholds = np.array([0, 0.012, 0.025, 0.045, 0.07, 0.1, 0.14, 0.19, 0.26, 0.38, 0.55, 2])
    results = np.zeros((len(thresholds), 6))
    oof = []
    for region in [*sorted(set(regions)), "release"]:
        keep = regions != region
        f = ExtraTreesRegressor(
            n_estimators=72,
            max_depth=11,
            min_samples_leaf=10,
            max_features=0.82,
            n_jobs=6,
            random_state=75281,
        )
        f.fit(x[keep], y[keep], sample_weight=w[keep])
        head = arrays(f)
        if region == "release":
            weight = WORK / "crease.npz"
            np.savez_compressed(weight, **head)
            continue
        f.n_jobs = 1
        for reg, (xx, _, angle, gap, match, opts) in groups:
            if reg != region:
                continue
            a, b, c = f.predict(xx).T
            s = 0.50 * a + 0.32 * b + 0.18 * c
            s[0] = 0.0
            event = agreement.evidence(opts, xx, s)
            oof.append((event, s, angle, gap, match))
            j = s.argmax()
            ids = np.where(s[j] - s[0] >= thresholds, j, 0)
            bm = match[0]
            results += np.column_stack(
                [
                    ids != 0,
                    match[ids] & ~bm,
                    ~match[ids] & bm,
                    angle[0] - angle[ids],
                    gap[0] - gap[ids],
                    (gap[ids] <= 0.5).astype(int) - int(gap[0] <= 0.5),
                ]
            )
    valid = np.flatnonzero(
        (results[:, 1] >= results[:, 2])
        & (results[:, 3] >= 0)
        & (results[:, 4] >= 0)
        & (results[:, 5] >= 0)
    )
    best = max(
        valid, key=lambda k: results[k, 3] + 2 * results[k, 4] + 4 * (results[k, 1] - results[k, 2])
    )
    policies = [
        None,
        *[
            dict(use=u, degrees=d, metres=m, contrast=h)
            for u in ("colour edge", "learned")
            for d in (2.5, 5, 8)
            for m in (0.35, 0.55, 0.8)
            for h in (1.5, 4, 8)
        ],
    ]
    totals = np.zeros((len(policies), 6))
    for event, s, angle, gap, match in oof:
        ids = np.array([agreement.decide(event, s, thresholds[best], pol) for pol in policies])
        totals += np.column_stack(
            [
                ids != 0,
                match[ids] & ~match[0],
                ~match[ids] & match[0],
                angle[0] - angle[ids],
                gap[0] - gap[ids],
                (gap[ids] <= 0.5).astype(int) - int(gap[0] <= 0.5),
            ]
        )
    safe = np.flatnonzero(
        (totals[:, 1] - totals[:, 2] >= totals[0, 1] - totals[0, 2])
        & (totals[:, 3] >= totals[0, 3])
        & (totals[:, 4] >= totals[0, 4])
        & (totals[:, 5] >= totals[0, 5])
    )
    which = max(
        safe, key=lambda k: totals[k, 3] + 2 * totals[k, 4] + 4 * (totals[k, 1] - totals[k, 2])
    )
    report = dict(
        version="wing-crease-fit-v1",
        weights=digest(weight),
        improvement=float(thresholds[best]),
        examples=len(x),
        calibrationRoofs=len(collected),
        seeds=len(groups),
        regions=sorted(set(regions)),
        thresholds=thresholds.tolist(),
        metrics=[
            "changed",
            "regainedMatch",
            "lostMatch",
            "totalAngleErrorReductionDeg",
            "totalEndpointErrorReductionM",
            "bothEndsNet",
        ],
        outOfRegion=results.round(3).tolist(),
        selected=int(best),
        agreement=policies[which],
        agreementIndex=int(which),
        agreementPolicies=policies,
        agreementValidation=totals.round(3).tolist(),
    )
    write(WORK / "crease-final.json", report)
    import shutil

    shutil.copyfile(weight, model.STEM.with_suffix(".npz"))
    shutil.copyfile(WORK / "crease-final.json", model.STEM.with_suffix(".json"))
    print("Optical agreement", policies[which], totals[which], flush=True)
    print(report["seeds"], thresholds[best], results[best], flush=True)


if __name__ == "__main__":
    train()
