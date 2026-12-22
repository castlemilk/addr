"""Fit roof-family and terrace-step decisions on separate training and calibration tiles."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .. import roof_terrace_weights as model
from ..roof_terrace_evidence import RoofImage
from . import terrace_samples as data
from .small_eave_returns import read, shell, write

FAMILIES = ("low", "mixed", "pitched")


def fold_samples(reader, tri, origin, g, uid):
    from shapely.geometry import LineString

    from .prepare_roof_crests import surveyed_crests
    from .terrace_step_reference import aligned_labels

    surveyed = surveyed_crests(tri)
    surveyed["valley"] = data.bank.aerial.surveyed_valleys(tri)
    gold = np.asarray([p for k in ("hip", "ridge", "valley") for p in surveyed[k]]).reshape(
        -1, 2, 2
    )
    gold = (gold * [1 / g, -1 / g] + origin - reader.origin) * reader.scale
    seed = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    # Use misplaced continuations and plausible corner-to-interior proposals as hard negatives.
    ring = reader.ring
    centre = np.asarray(reader.roof.representative_point().coords[0])
    a = ring[rng.integers(len(ring), size=11)]
    b = ring[rng.integers(len(ring), size=11)]
    share = rng.uniform(0.25, 0.75, (len(b), 1))
    mix = b * share + centre * (1 - share)
    decoys = list(np.stack((a, mix), axis=1))
    if len(gold):
        uv = gold[:, 1] - gold[:, 0]
        normal = uv[:, ::-1] * [-1, 1] / np.maximum(np.linalg.norm(uv, axis=1, keepdims=True), 1e-7)
        decoys.extend(
            gold + normal[:, None] * rng.choice([-1.5, 1.5], len(gold))[:, None, None] / reader.g
        )
    envelope = reader.roof.buffer(0.12 / reader.g)
    negatives = np.array(
        [
            p
            for p in decoys
            if np.linalg.norm(p[1] - p[0]) * reader.g > 1.7 and envelope.covers(LineString(p))
        ]
    ).reshape(-1, 2, 2)
    negatives = negatives[aligned_labels(negatives, gold, reader.g) == 0]
    paths = np.concatenate([gold, negatives])
    if not len(paths):
        return [], []
    return reader.fold_features(paths), [1] * len(gold) + [0] * len(negatives)


def samples(job):
    split, tile, mode = job
    cv2.setNumThreads(1)
    folder = data.WORK / split / tile
    inputs, answers = read(folder / "inputs.json"), read(folder / "answers.json")
    values, labels, owners = [], [], []
    for row in inputs:
        uid, g = row["id"], row["g"]
        ans = answers[uid]
        tri = np.asarray(ans["mesh"])
        label, _ = data.surface_label(tri)
        if mode == "step" and label != "low":
            continue
        roof = shell(row)
        im, peers = data.bank.aerial.photographs(folder, row)
        for photo in [im, *peers] if split in ("train", "steptrain") else [im]:
            reader = RoofImage(photo, roof, g)
            if mode == "family":
                x = reader.features()
                if x is None:
                    continue
                values.append(x)
                labels.append(FAMILIES.index(label))
                owners.append(uid)
            elif mode == "fold":
                x, y = fold_samples(reader, tri, ans["pixelOrigin"], g, uid)
                values.extend(x)
                labels.extend(y)
                owners.extend([uid] * len(y))
            else:
                from .. import roof_terrace_steps as steps
                from .terrace_step_reference import aligned_labels, surveyed_steps

                paths = steps.candidates(reader)
                if not len(paths):
                    continue
                gold = surveyed_steps(tri, ans["pixelOrigin"], g)
                labels.extend(aligned_labels(reader.origin + paths / reader.scale, gold, g))
                values.extend(steps.features(reader, paths))
                owners.extend([uid] * len(paths))
    out = data.WORK / "features"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{mode}-{split}-{tile}.npz", x=values, y=labels, roofs=owners)
    return split, tile, len(values)


def extract(mode):
    jobs = [(s, t, mode) for s in ("train", "validation") for t in data.GROUPS[s]]
    if mode == "step":
        jobs.extend(("steptrain", t, mode) for t in data.TRAIN)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(samples, jobs):
            print(*result, flush=True)


def matrix(split, mode):
    parts = []
    for source in ("train", "steptrain") if mode == "step" and split == "train" else (split,):
        for tile in data.GROUPS[split]:
            with np.load(
                data.WORK / "features" / f"{mode}-{source}-{tile}.npz", allow_pickle=False
            ) as f:
                if len(f["y"]):
                    parts.append((f["x"], f["y"], f["roofs"]))
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


def freeze(trees, prefix):
    roots, parts, offset = [], [], 0
    for tree in trees.estimators_:
        t = tree.tree_
        roots.append(offset)
        votes = t.value[:, 0]
        parts.append(
            [
                t.feature,
                t.threshold,
                t.children_left + offset,
                t.children_right + offset,
                votes / votes.sum(axis=1, keepdims=True),
            ]
        )
        offset += t.node_count
    names = ("features", "thresholds", "left", "right", "votes")
    out = {
        prefix + "_" + k: np.concatenate(v).astype(
            np.float64 if k == "thresholds" else np.float32 if k == "votes" else np.int32
        )
        for k, v in zip(names, zip(*parts, strict=True), strict=True)
    }
    out[prefix + "_roots"] = np.asarray(roots, dtype=np.int32)
    return out


def fit_head(mode):
    x, y, roofs = matrix("train", mode)
    vx, vy, v_roofs = matrix("validation", mode)
    if set(roofs) & set(v_roofs):
        raise ValueError("Repeated roof across training and calibration")
    counts = Counter(roofs)
    weights = np.array([1 / counts[uid] for uid in roofs])
    estimator = ExtraTreesClassifier(
        n_estimators=96,
        max_depth=12,
        min_samples_leaf=2,
        max_features=0.70,
        class_weight="balanced",
        random_state=207,
        n_jobs=3,
    )
    estimator.fit(x, y, sample_weight=weights)
    params = freeze(estimator, mode)
    predictions = model.probabilities(mode, vx, params)
    if not np.allclose(predictions, estimator.predict_proba(vx), atol=1e-5):
        raise ValueError("Portable weights differ from the fitted estimator")
    np.savez_compressed(data.WORK / f"{mode}-weights.npz", **params)
    report = dict(
        trainRoofs=len(set(roofs)),
        validationRoofs=len(set(v_roofs)),
        trainExamples=len(y),
        validationExamples=len(vy),
        trainByClass=np.bincount(y).tolist(),
        validationByClass=np.bincount(vy).tolist(),
    )
    if mode == "family":
        # Protect pitched roofs first, with a separate check on genuinely mixed structures.
        for cut in np.arange(0.40, 1.001, 0.01):
            kept = predictions[:, 0] >= cut
            if not np.any(kept & (vy == 2)) and np.mean(kept[vy == 1]) <= 0.06:
                break
        report.update(
            lowCut=round(float(cut), 2), validationAtCut=np.bincount(vy[kept], minlength=3).tolist()
        )
    elif mode == "fold":
        cut = float(np.quantile(predictions[vy == 1, 1], 0.015))
        kept = predictions[:, 1] >= cut
        report.update(foldCut=cut, validationAtCut=np.bincount(vy[kept], minlength=2).tolist())
    else:
        for cut in np.arange(0.40, 1.001, 0.01):
            kept = predictions[:, 1] >= cut
            if kept.any() and np.mean(vy[kept]) >= 0.83:
                break
        report.update(
            stepCut=round(float(cut), 2),
            validationAtCut=np.bincount(vy[kept], minlength=2).tolist(),
        )
    write(data.WORK / f"{mode}-fit.json", report)
    print(mode, report, flush=True)


def publish():
    params, card = {}, {"version": model.VERSION, "families": list(FAMILIES)}
    for head in ("family", "step", "fold", "annex", "relief"):
        with np.load(data.WORK / f"{head}-weights.npz", allow_pickle=False) as saved:
            params.update({k: saved[k] for k in saved.files})
        card[head] = read(data.WORK / f"{head}-fit.json")
    np.savez_compressed(model.WEIGHTS, **params)
    card["weightsSha256"] = hashlib.sha256(model.WEIGHTS.read_bytes()).hexdigest()
    card["trainingTiles"], card["validationTiles"] = data.TRAIN, data.CALIBRATE
    card["stepsByView"] = read(data.WORK / "step-calibration.json")["policy"]
    source = model.CARD.parents[2]
    card["inferenceSha256"] = {
        f: hashlib.sha256((source / f).read_bytes()).hexdigest()
        for f in (
            "roof_form_router.py",
            "roof_terrace_annex.py",
            "roof_terrace_evidence.py",
            "roof_terrace_steps.py",
            "roof_terrace_weights.py",
        )
    }
    write(model.CARD, card)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["family", "step", "fold", "publish"])
    stage = parser.parse_args().stage
    if stage == "publish":
        publish()
    else:
        extract(stage)
        fit_head(stage)
