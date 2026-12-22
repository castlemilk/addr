"""Fit native continuity, line-centering and competing-fold weights on surveyed training roofs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .. import roof_line_continuity as model
from ..scene_training import atomic_json
from .continuity_cases import cases
from .edit_crest_weights import write_atomic_npz
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs

WORK = Path(".run/roof-line-continuity-v12")
REPORT = Path("docs/mooroolbark-residential/roof-line-continuity-v12")


def label_stations(points, u, refs, g):
    p = np.asarray(refs, float).reshape(-1, 2, 2)
    if not len(p):
        return np.zeros(len(points), int)
    lens, unit, _ = model.v11.directions(p)
    take = abs(unit @ u) > np.cos(np.deg2rad(10))
    p, lens, unit = p[take], lens[take], unit[take]
    if not len(p):
        return np.zeros(len(points), int)
    rel = points[:, None] - p[None, :, 0]
    along = np.einsum("nmk,mk->nm", rel, unit)
    offset = (rel - np.clip(along, 0, lens)[:, :, None] * unit[None]) * g
    dist = np.linalg.norm(offset, axis=2).min(1)
    return np.where(dist < 0.42, 1, np.where(dist > 0.72, 0, -1))


def collect(job):
    cv2.setNumThreads(1)
    arrays = {k: [] for k in ("axis", "axisY", "tail", "tailY", "rank", "rankY")}
    ids = []
    for uid, photo, roof, g, truth, _ in cases(job):
        seed = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "big")
        rng = np.random.default_rng(seed)
        ids.append(uid)
        frame = model.Aerial(photo, roof, g)

        def record(line, kind, meta=None, *, frame=frame, g=g, truth=truth, rng=rng):
            obs = frame.trace(line)
            if obs is None:
                return
            t, vals, u, length = obs
            x = model.measurements(t, vals, 0, length, kind)
            y = label_stations(line[0] + t[:, None] * u / g, u, truth[kind], g)
            inside = (t >= 0) & (t <= length)
            if meta is not None and inside.any():
                certain = y[inside]
                if (certain == 1).mean() >= 0.7 or (certain == 0).mean() >= 0.7:
                    arrays["rank"].append(np.r_[x[inside].mean(0), meta][None])
                    arrays["rankY"].append(np.array([(certain == 1).mean() >= 0.7], int))
            for key, mask in (("axis", inside), ("tail", ~inside)):
                eligible = np.flatnonzero(mask & (y >= 0))
                if len(eligible):
                    pick = rng.choice(eligible, min(15, len(eligible)), replace=False)
                    arrays[key].append(x[pick])
                    arrays[key + "Y"].append(y[pick])

        for kind in model.KINDS:
            refs = np.asarray(truth[kind], float).reshape(-1, 2, 2)
            for j in rng.permutation(len(refs))[:8]:
                p = refs[j]
                u, length = model.unit(p)
                if length * g < 2.5:
                    continue
                # Partial seeds from real folds, both cap edges, look-alike texture and verified beyond-end negatives.
                middle = rng.uniform(0.1, 0.36)
                end = rng.uniform(0.61, 0.96)
                q = p[0] + np.array([middle, end])[:, None] * (p[1] - p[0])
                normal = model.perpendicular(u)
                record(q + rng.uniform(-0.12, 0.12, (2, 1)) * normal / g, kind)
                offset = rng.choice([-1, 1]) * rng.uniform(0.55, 1.65) / g
                record(q + offset * normal, kind)
        if frame.usable and seed % 3 == 0:
            draw = model.v11.predict(photo, roof, g)["reviewCrests"]
            rows = draw["lines"]
            nodes = [a["point"] for a in draw["apexes"]]
            for r in rows:
                p = np.array(r["points"])
                u, _ = model.unit(p)
                count = sum(model.known_junction(q, r["id"], u, rows, nodes, g) for q in p)
                record(p, r["kind"], [r.get("score", 0), count])
                # Compare the selected axis against a competing parallel trace with the same detector confidence.
                twin = p + rng.choice([-1, 1]) * rng.uniform(0.55, 1.4) * model.perpendicular(u) / g
                degree = sum(model.known_junction(q, r["id"], u, rows, nodes, g) for q in twin)
                record(twin, r["kind"], [r.get("score", 0), degree])
    out = {k: np.concatenate(v) for k, v in arrays.items()}
    out["ids"] = ids
    target = WORK / "training" / (job[0] + ".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_atomic_npz(target, out)
    print(job[0], len(ids), len(out["tailY"]), len(out["rankY"]), flush=True)


def coefficients(x, y, *, optical=True):
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Each head requires positive and negative evidence")
    x = x.astype(np.float64)
    # A fixed distance penalty causes shortening even when the same roof edge remains visible.
    # Distance still limits the search geometrically. The learned pixel scores are invariant to it.
    idx = model.FEATURES.index("distance_from_seed")
    if optical:
        x[:, idx] = 0
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.015)
    x = (x - mean) / scale
    mass = np.where(y > 0, 0.5 / (y > 0).sum(), 0.5 / (y == 0).sum())

    def objective(p):
        z = x @ p[:-1] + p[-1]
        err = mass * (expit(z) - y)
        return mass @ (np.logaddexp(0, z) - y * z) + 0.001 * (p[:-1] @ p[:-1]), np.r_[
            x.T @ err + 0.002 * p[:-1], err.sum()
        ]

    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=180, ftol=1e-12),
    )
    if not result.success:
        raise ValueError(result.message)
    w = result.x[:-1] / scale
    return w.astype("f"), np.float32(result.x[-1] - mean @ w)


def fit(workers):
    WORK.mkdir(parents=True, exist_ok=True)
    train = [j for j in jobs("train") if j[1] == "bern"]
    with ProcessPoolExecutor(workers) as p:
        list(p.map(collect, train))
    params = {}
    counts = {}
    heads = []
    intercepts = []
    ids = set()
    paths = [WORK / "training" / (j[0] + ".npz") for j in train]
    for key in ("axis", "tail", "rank"):
        xx = []
        yy = []
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                xx.append(z[key])
                yy.append(z[key + "Y"])
                ids.update(map(str, z["ids"]))
        x, y = np.concatenate(xx), np.concatenate(yy)
        w, b = coefficients(x, y)
        if key == "rank":
            params.update(rank=w, rankBias=b)
        else:
            heads.append(w)
            intercepts.append(b)
        counts[key] = dict(positive=int(y.sum()), negative=int((y == 0).sum()))
    params.update(kernel=np.stack(heads), bias=np.array(intercepts, dtype="f"))
    write_atomic_npz(WORK / "weights.npz", params)
    atomic_json(
        WORK / "fit.json",
        dict(
            trainingRoofs=len(ids),
            areas=train,
            examples=counts,
            trainingIds=sorted(ids),
            hashes={p.name: digest(p) for p in paths},
        ),
    )
    print("Fitted", counts, flush=True)


def load_weights():
    with np.load(WORK / "weights.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    fit(parser.parse_args().workers)
