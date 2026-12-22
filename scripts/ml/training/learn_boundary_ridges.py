"""Train physical cross-boundary ridges with disjoint real photographs and finite survey segments."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import boundary_ridges as model
from . import boundary_ridge_cases as cases
from . import learn_ridge_stop_choice as fit
from .swiss_valley_labels import roof_heights

old, OUT, WORK = cases.old, cases.OUT, cases.WORK


def reverse(r):
    return dict(
        r,
        source=r["peer"],
        peer=r["source"],
        sourceEave=r["peerEave"],
        peerEave=r["sourceEave"],
        sourceLines=r["peerLines"],
        peerLines=r["sourceLines"],
    )


def possible(r, im):
    baseline = cases.baseline(im, r)
    proposals = model.proposals(
        im,
        model.previous.footprint(r["sourceEave"]),
        r["g"],
        r["sourceLines"],
        dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"]),
        baseline,
    )
    return baseline, proposals


def measured_faces(path, mesh, origin):
    a, b = path
    n = model.normal(model.unit(b - a))
    offsets = np.array([-1.75, -1.30, -0.43, 0, 0.43, 1.30, 1.75])
    pos = (
        a
        + np.array([0.22, 0.39, 0.55, 0.72, 0.83])[:, None, None] * (b - a)
        + offsets[None, :, None] * n
    )
    xyz = (pos - origin) * [1.0, -1.0]
    z = roof_heights(xyz.reshape(-1, 2), mesh)[0].reshape(5, -1)
    valid = np.isfinite(z).all(1)
    if valid.sum() < 2:
        return False
    z = z[valid]
    central = z[:, 2:5].max(1)
    # A height step has one level shoulder; a raised crest descends on both sides.
    drop = np.minimum(central - z[:, :2].mean(1), central - z[:, -2:].mean(1))
    return np.median(drop) > 0.105


def distance(p, q):
    """Teach the finite one-to-one match and full coverage used by the survey benchmark."""
    d = p[1] - p[0]
    v = q[1] - q[0]
    lp = np.linalg.norm(d)
    lq = np.linalg.norm(v)
    if min(lp, lq) < 0.01 or d @ v / (lp * lq) < np.cos(np.deg2rad(10.0)):
        return False, False
    short, long = (p, q) if lp <= lq else (q, p)
    along = model.unit(long[1] - long[0])
    station = np.clip((short - long[0]) @ along, 0, max(lp, lq))
    if np.linalg.norm(short - long[0] - station[:, None] * along, axis=1).max() > 0.5:
        return False, False

    def fraction(points, ref):
        u = model.unit(ref[1] - ref[0])
        n = model.normal(u)
        xy = (points - ref[0]) @ np.stack([u, n]).T
        bounds = ((0.0, np.linalg.norm(ref[1] - ref[0])), (-0.5, 0.5))
        lo = 0.0
        hi = 1.0
        for axis, (a, b) in enumerate(bounds):
            start, end = xy[:, axis]
            if abs(end - start) < 1e-10:
                if start < a or start > b:
                    return 0.0
                continue
            a, b = sorted(((a - start) / (end - start), (b - start) / (end - start)))
            lo = max(a, lo)
            hi = min(b, hi)
        return max(0.0, hi - lo)

    share = min(fraction(p, q), fraction(q, p))
    return share >= 0.50, share >= 0.90


def truth(p, labels):
    join = good = False
    for ref in labels:
        near, na = distance(p.near, ref["source"])
        far, fa = distance(p.far, ref["peer"])
        if near and far:
            join = True
            if na and fa:
                good = True
                break
    return int(join), int(good)


def matching_bearing(proposal, refs):
    """A crest can supply the correct bearing even when its finite drawing is too long."""
    for r in refs:
        for path, target in ((proposal.near, r["source"]), (proposal.far, r["peer"])):
            a = model.alignment(target, path)
            if a[0] < 0.54 or a[1] > 0.58 or a[2] < 0.974 or a[5] < 0.40:
                break
        else:
            return 1
    return 0


def fitting_views(r, proposals, refs):
    """Model short or misleading independent strokes on fitting roofs, keeping their original pixels."""
    seed = int.from_bytes(hashlib.sha256((r["source"] + r["peer"]).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    # A ridge detector can follow an aligned wrong strip on both roofs. Include
    # high-contrast one-sided steps as well as imprecise detections of actual crests.
    decoys = [p for p in proposals if not truth(p, refs)[0]]
    cases = []
    if decoys:
        likely = sorted(
            decoys, key=lambda p: -sum(slot is not None for slot in (p.source_slot, p.peer_slot))
        )
        p = likely[rng.integers(min(5, len(likely)))]
        cases.append((p.near, p.far))
    if refs:
        target = refs[rng.integers(len(refs))]
        cases.append((target["source"], target["peer"]))
    for near, far in cases:
        out = r.copy()
        for key, points in (("sourceLines", near), ("peerLines", far)):
            vector = points[1] - points[0]
            n = model.normal(model.unit(vector))
            deformation = rng.uniform(-0.33, 0.33, 2)[:, None] * n
            remote = (
                points[0]
                + np.array([rng.uniform(0, 0.21), rng.uniform(0.79, 1)])[:, None] * vector
                + deformation
            )
            out[key] = [
                dict(
                    kind="ridge",
                    points=(remote / r["g"]).tolist(),
                    score=float(rng.uniform(0.44, 0.87)),
                )
            ]
        yield out


def sample(job):
    split, idx, r = job
    if split not in ("train", "dev"):
        raise ValueError("Fitting accepts only training and development pairs")
    cv2.setNumThreads(1)
    views = [r, reverse(r)]
    if split == "train":
        extra = views[idx % 2].copy()
        extra[["sourceLines", "peerLines"][idx % 2]] = []
        views.append(extra)
    im = cases.image(r)
    out = []
    for pair in views:
        baseline, proposals = possible(pair, im)
        refs, _ = cases.reference(pair)
        if split == "train" and pair is r:
            views.extend(fitting_views(r, proposals, refs))
        ms = [np.asarray(cases.meshes(pair["tile"])[pair[k]]) for k in ("source", "peer")]
        orig = np.asarray(pair["origin"]) * pair["g"]
        arrays = []
        ends = []
        labels = []
        clearance = {}
        for p in proposals:
            y1, y2 = truth(p, refs)
            ok = []
            for i, path in enumerate((p.near, p.far)):
                key = (i, *np.rint(path.ravel() / 0.07).astype(int))
                if key not in clearance:
                    clearance[key] = measured_faces(path, ms[i], orig)
                ok.append(clearance[key])
            arrays.append(p.features)
            ends.append(np.stack([p.near, p.far]))
            labels.append(
                [
                    y1,
                    y2,
                    int(all(ok)),
                    int(p.source_slot is None or p.peer_slot is None),
                    p.origin,
                    matching_bearing(p, refs),
                ]
            )
        if split == "train":
            out.append((arrays, labels))
        else:
            out.append(
                dict(
                    x=arrays,
                    y=labels,
                    paths=ends,
                    truth=[t["peer"] for t in refs],
                    baseline=[np.array(q["points"]) * pair["g"] for q in baseline],
                )
            )
    return out


def collect(split):
    jobs = cases.records(split)
    with ProcessPoolExecutor(6) as pool:
        groups = [
            v
            for parts in pool.map(sample, [(split, i, r) for i, r in enumerate(jobs)], chunksize=2)
            for v in parts
        ]
    if split == "train":
        x = np.concatenate([np.stack(a) for a, _ in groups if a])
        y = np.concatenate([np.vstack(b) for _, b in groups if b])
        np.savez_compressed(WORK / "train.npz", x=x, y=y)
        print(
            "trained features",
            len(jobs),
            "pairs",
            len(x),
            "alternatives",
            y[:, :3].sum(0).tolist(),
            flush=True,
        )
    else:
        # Flat arrays plus offsets keep the calibration groups immutable and pickle-free.
        x = np.concatenate([np.stack(q["x"]) for q in groups if len(q["x"])])
        y = np.concatenate([np.vstack(q["y"]) for q in groups if len(q["x"])])
        paths = np.concatenate([np.stack(q["paths"]) for q in groups if q["paths"]])
        info = [
            dict(
                n=len(q["x"]),
                truth=np.asarray(q["truth"]).tolist(),
                baseline=np.asarray(q["baseline"]).tolist(),
            )
            for q in groups
        ]
        np.savez_compressed(WORK / "dev.npz", x=x, y=y, paths=paths)
        old.corpus.save(WORK / "dev-groups.json", info)
        print("calibration features", len(jobs), len(x), y[:, :3].sum(0).tolist(), flush=True)


def train():
    train = np.load(WORK / "train.npz")
    dev = np.load(WORK / "dev.npz")
    weights = {}
    scores = []
    for j, name in ((0, "cross"), (1, "axis"), (2, "relief"), (5, "bearing")):
        x = train["x"]
        y = train["y"][:, j]
        learner = HistGradientBoostingClassifier(
            max_depth=5,
            max_leaf_nodes=21,
            min_samples_leaf=18,
            max_iter=170,
            learning_rate=0.072,
            l2_regularization=3.8,
            early_stopping=False,
            random_state=63182 + j,
        ).fit(x, y)
        w = fit.previous.prior.trees.export(learner)
        p = model.base.core.prob(w, dev["x"])
        if not np.allclose(p, learner.predict_proba(dev["x"])[:, 1], atol=1e-7):
            raise ValueError("Export differs")
        path = OUT / (name + ".npz")
        np.savez_compressed(path, **w)
        weights[name] = model.base.core.parent.whole.sha(path)
        scores.append(p)
    ratings = np.column_stack([*scores, dev["x"][:, -2:]])
    conf = model.confidence(ratings)
    info = old.read(WORK / "dev-groups.json")
    packed = []
    start = 0
    for group in info:
        count = group["n"]
        stop = start + count
        all_paths = dev["paths"][start:stop]
        flags = dev["y"][start:stop, 3].astype(int)
        proposals = [
            model.Proposal(q[0], q[1], 0, None if flag else 0, None if flag else 0, None, None)
            for q, flag in zip(all_paths, flags, strict=True)
        ]
        group["baselineScore"] = cases.measure(group["truth"], group["baseline"])
        packed.append((proposals, conf[start:stop], flags, group))
        start = stop
    joined = []
    for i, (p, v, _, group) in enumerate(packed):
        peer, peer_v, _, _ = packed[i ^ 1]
        p, v = model.reconcile(p, v, peer, peer_v, {})
        arms = np.array([int(q.source_slot is None or q.peer_slot is None) for q in p], dtype=int)
        joined.append((p, v, arms, group))
    packed = joined
    old_misses = sum(len(q["truth"]) - len(q["baselineScore"]["matches"]) for q in info)
    old_false = sum(len(q["baseline"]) - len(q["baselineScore"]["matches"]) for q in info)
    old_length = sum(q["baselineScore"]["coveredM"] for q in info)
    # Calibrate the emitted drawings, caching the geometry score for each unique selection.
    tables = [{} for group in info]
    choices = []
    for both in np.arange(0.26, 0.921, 0.05):
        for single in np.arange(0.36, 0.971, 0.05):
            missed = fp = 0
            covered = 0.0
            for h, (proposals, v, arms, group) in enumerate(packed):
                kept = []
                for j in np.argsort(-v, kind="stable"):
                    if v[j] < ((both, single)[arms[j]]) or any(
                        model.similar(proposals[j], proposals[k]) for k in kept
                    ):
                        continue
                    kept.append(j)
                key = tuple(sorted(kept))
                memo = tables[h]
                if key not in memo:
                    s = cases.measure(group["truth"], [proposals[j].far.tolist() for j in key])
                    hit = len(s["matches"])
                    memo[key] = (len(group["truth"]) - hit, len(key) - hit, s["coveredM"])
                a, b, c = memo[key]
                missed += a
                fp += b
                covered += c
            choices.append((missed, fp, covered, float(both), float(single)))
    # Compare alternatives at the previous false-join budget, allowing a small
    # rate per true crossing when more links are recovered on development roofs.
    n = sum(len(q["truth"]) for q in info)
    feasible = [v for v in choices if v[1] <= max(old_false, int(0.055 * n)) and v[0] <= old_misses]
    pool = feasible or choices
    best = max(pool, key=lambda z: -z[0] - 1.7 * z[1] + 0.035 * z[2])
    old.corpus.save(
        OUT / "model.json",
        dict(
            weights=weights,
            cuts=list(best[3:]),
            sampleCount=len(train["x"]),
            trainPairs=len(old.read(OUT / "registration.json")["train"]),
            developmentPairs=len(info) // 2,
            developmentDirected=len(info),
            developmentTruth=n,
            priorDevelopment=[old_misses, old_false, old_length],
            newDevelopment=list(best[:3]),
            parent=data_parent(),
            featureCount=int(train["x"].shape[1]),
        ),
    )
    print("Development", n, old_misses, old_false, old_length, "to", best, flush=True)


def data_parent():
    return cases.data.PARENT.name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "dev", "fit"))
    stage = p.parse_args().stage
    if stage == "fit":
        train()
    else:
        collect(stage)
