"""Supervise fold continuation and termination on disjoint native roof photographs and surveys."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import vicmap_junction_ends as model
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from . import vicmap_junction_sources as sources
from .fit_mooroolbark_vicmap import seed
from .vicmap_junction_sources import OUT


def direction(path):
    v = path[1] - path[0]
    return v / max(1.0e-8, np.linalg.norm(v))


def support(segments, kinds, ray, kind, g, complete):
    """Label union coverage along this half of an axis, including survey lines split at nodes."""
    n = np.linalg.norm(ray[1] - ray[0])
    if n * g < 0.48:
        return -1
    u = direction(ray)
    v = segments[:, 1] - segments[:, 0]
    length = np.linalg.norm(v, axis=1)
    agree = np.abs(v @ u) / np.maximum(length, 1.0e-8) > 0.972
    offset = (segments - ray[0]) @ u
    pos = ray[0] + np.linspace(0.08, 0.92, 11)[:, None] * (ray[1] - ray[0])
    vec = pos[None] - segments[:, :1]
    dist = (
        abs(vec[:, :, 0] * v[:, None, 1] - vec[:, :, 1] * v[:, None, 0])
        * g
        / np.maximum(length[:, None], 1.0e-8)
    )
    at = (pos - ray[0]) @ u
    aligned = (
        agree[:, None]
        & (at >= offset.min(1)[:, None] - 0.16 / g)
        & (at <= offset.max(1)[:, None] + 0.16 / g)
        & (dist < 0.32)
    )

    def frac(selected):
        return aligned[selected].any(0).mean() if selected.any() else 0.0

    known = frac(kinds == kind)
    if known >= 0.67:
        return 1
    if known > 0.20:
        return -1
    return 0 if complete or frac(kinds < 0) > 0.65 else -1


def natural_axes(paths, ks, g):
    """Collect physical meetings, collapsing collinear arms of the same class before pairing."""
    if not len(paths):
        return []
    vec = paths[:, 1] - paths[:, 0]
    size = np.linalg.norm(vec, axis=1)
    unit = vec / np.maximum(size[:, None], 1.0e-7)
    nodes = []
    for p in paths[ks >= 0].reshape(-1, 2):
        if any(np.linalg.norm(p - n[0]) * g < 0.24 for n in nodes):
            continue
        t = np.einsum("ij,ij->i", p - paths[:, 0], unit)
        closest = paths[:, 0] + unit * np.clip(t, 0, size)[:, None]
        ids = np.flatnonzero(
            (np.linalg.norm(closest - p, axis=1) * g <= 0.20) & (ks >= 0) & (size * g > 0.65)
        )
        axes = []
        for i in ids:
            if not any(abs(unit[i] @ v) > 0.976 and ks[i] == kind for v, kind in axes):
                axes.append((unit[i], ks[i]))
        if len(axes) >= 2:
            nodes.append((p, axes))
    return [
        (p, a, b) for p, axes in nodes for a, b in combinations(axes, 2) if abs(a[0] @ b[0]) < 0.90
    ]


def detector(photo, g):
    gray = cv2.cvtColor(np.asarray(photo.convert("RGB")), cv2.COLOR_RGB2GRAY)
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:
        return np.empty((0, 2, 2))
    ls = raw.reshape(-1, 2, 2).astype(float)
    n = np.linalg.norm(ls[:, 1] - ls[:, 0], axis=1) * g
    order = np.argsort(-n, kind="stable")
    return ls[order[n[order] >= 1.2][:100]]


def situations(photo, frame, marks, g, complete, rng):
    paths = np.array([[m["points"][0], m["points"][-1]] for m in marks], float).reshape(-1, 2, 2)
    ks = np.array(
        [model.KINDS.index(m["kind"]) if m["kind"] in model.KINDS else -1 for m in marks], int
    )
    optical = detector(photo, g)
    cases = []
    for p, a, b in natural_axes(paths, ks, g):
        cases.append(("survey junction" if complete else "local junction", p, a, b))
    crease = np.flatnonzero(ks >= 0)
    rng.shuffle(crease)
    for i in crease[:15]:
        p = paths[i]
        if np.linalg.norm(p[1] - p[0]) * g < 2.2:
            continue
        u = direction(p)
        mid = p[0] + (p[1] - p[0]) * rng.uniform(0.26, 0.74)
        v = np.array([-u[1], u[0]])
        angle = rng.uniform(-0.7, 0.7)
        cross = v * np.cos(angle) + u * np.sin(angle)
        kinds = [j for j in range(3) if j != ks[i]]
        other = rng.choice(kinds)
        cases.append(("fold with competing axis", mid, (u, ks[i]), (cross, other)))
        # Include actual bright tile patterns, panel borders and shadows crossing a marked crease.
        for line in optical:
            intersect = model.crossing(p, line, g)
            if intersect is not None and abs(u @ direction(line)) < 0.89:
                cases.append(
                    ("optical competitor", intersect, (u, ks[i]), (direction(line), other))
                )
                break
    if complete:
        for a, b in combinations(optical[:15], 2):
            pos = model.crossing(a, b, g)
            if pos is not None:
                cases.append(
                    (
                        "optical crossing",
                        pos,
                        (direction(a), rng.integers(3)),
                        (direction(b), rng.integers(3)),
                    )
                )
    selected = []
    families = {k for k, *_ in cases}
    for family in sorted(families):
        sub = [c for c in cases if c[0] == family]
        cap = 16 if "junction" in family else 7
        ids = rng.choice(len(sub), min(len(sub), cap), replace=False)
        selected.extend(sub[i] for i in sorted(ids))
    labels = []
    pairs = []
    centers = []
    types = []
    tags = []
    for family, p, a, b in selected:
        arms = np.array([-a[0], a[0], -b[0], b[0]])
        # Draw from the same length distribution on present and absent arms. Clip to the actual eave.
        dist = rng.uniform(1.35, 4.8, 4)
        stations = np.linspace(0.10, 1, 13)
        pts = p[None, None] + arms[:, None] * dist[:, None, None] * stations[None, :, None] / g
        inside = np.minimum.accumulate(model.sample(frame.eave, pts) > 0.05, axis=1)
        dist *= np.where(inside, stations[None, :], 0).max(1)
        if min(dist) < 0.56:
            continue
        ends = p + arms * dist[:, None] / g
        kinds = [a[1], b[1]]
        target = [
            support(paths, ks, np.stack((p, e)), kinds[i // 2], g, complete)
            for i, e in enumerate(ends)
        ]
        if max(target) < 0:
            continue
        labels.append(target)
        pairs.append(ends.reshape(2, 2, 2))
        centers.append(p)
        types.append(kinds)
        tags.append(family)
    return pairs, centers, types, labels, tags


def packet(job):
    k, r = job
    cv2.setNumThreads(1)
    photo, roof, g = field.photo_roof(k, r)
    frame = model.Photo(photo, roof, g)
    complete = k.startswith("ch-")
    marks = field.labels(k, r)
    rng = np.random.default_rng(seed("native-termination/" + r["id"]))
    pairs, centers, types, labels, tags = situations(photo, frame, marks, g, complete, rng)
    source_count = len(labels)
    # Native manually inspected examples explicitly mark each visible or unsupported arm.
    annotation = OUT / "native-fit-junctions.json"
    if not complete and annotation.exists():
        edits = json.loads(annotation.read_bytes())
        for d in edits:
            if d["id"] != r["id"]:
                continue
            if d["chip"] != r["chipSha256"]:
                raise ValueError("Native training photo changed")
            p = np.array(d["paths"])
            z = model.crossing(*p, g)
            if z is None:
                raise ValueError("Invalid reviewed training junction")
            pairs.append(p)
            centers.append(z)
            types.append([model.KINDS.index(j) for j in d["kinds"]])
            labels.append(d["arms"])
            tags.append("reviewed native crossing")
    x = frame.describe(pairs, centers, types)
    y = np.array(labels, int).reshape(-1, 4)
    counts = Counter(tags)
    counts["T with three known arms"] = sum(
        (np.array(t).min() >= 0 and sum(t) == 3) for t in labels[:source_count]
    )
    # Perturb observed junction placement on training imagery only. Targets refer to the original geometry.
    if len(x):
        z = np.asarray(centers)
        p = np.asarray(pairs)
        shift = rng.normal(0, 0.12, (len(x), 1, 2)) / g
        dp = p.reshape(-1, 4, 2) - z[:, None]
        angles = rng.uniform(-0.04, 0.04, (len(x), 2)).repeat(2, axis=1)
        shifted = (
            dp * np.cos(angles)[:, :, None]
            + dp[:, :, ::-1] * np.array([-1, 1]) * np.sin(angles)[:, :, None]
        )
        zz = z + shift[:, 0]
        aug = frame.describe((zz[:, None] + shifted).reshape(-1, 2, 2, 2), zz, types)
        x = np.concatenate((x, aug))
        y = np.concatenate((y, y))
        tags = tags + tags
    return r["id"], x, y, np.array(tags), counts, complete


def fit():
    stage = sources.enroll()
    jobs = stage["fit"]
    annotation = OUT / "native-fit-junctions.json"
    if annotation.exists():
        allowed = {r["id"] for k, r in jobs if not k.startswith("ch-")}
        if any(d["id"] not in allowed for d in json.loads(annotation.read_bytes())):
            raise ValueError("Evaluation annotation in the fit registry")
    xx = []
    yy = []
    ww = []
    counts = Counter()
    used = []
    raw = 0
    with ProcessPoolExecutor(6) as pool:
        for uid, x, y, tags, stats, complete in pool.map(packet, jobs, chunksize=5):
            if not len(x):
                continue
            used.append(uid)
            counts.update(stats)
            raw += int((y >= 0).sum()) // 2
            w = np.where(tags == "reviewed native crossing", 13.0, 1.0 if complete else 4.0)
            w *= np.where(np.sum(y == 1, axis=1) == 3, 1.9, 1.0)
            w = np.broadcast_to(w[:, None], y.shape)
            valid = y >= 0
            xx.append(x[valid])
            yy.append(y[valid])
            ww.append(w[valid])
    x = np.concatenate(xx)
    y = np.concatenate(yy)
    w = np.concatenate(ww)
    model_fit = HistGradientBoostingClassifier(
        max_iter=125,
        max_depth=4,
        max_leaf_nodes=15,
        min_samples_leaf=22,
        learning_rate=0.075,
        l2_regularization=1.8,
        early_stopping=False,
        random_state=7063,
    )
    model_fit.fit(x, y, sample_weight=w)
    target = OUT / "termination-weights.npz"
    np.savez_compressed(target, **prior.export(model_fit))
    card = dict(
        roofIds=sorted(used),
        roofs=len(used),
        enrolled=len(jobs),
        nativeRoofs=sum(not k.startswith("ch-") and r["id"] in used for k, r in jobs),
        originalLabelledArms=raw,
        trainingArms=len(y),
        positive=int(y.sum()),
        negative=int((y == 0).sum()),
        situations={k: int(v) for k, v in counts.items()},
        weights=old.sha(target),
        source=old.sha(Path(model.__file__)),
        trainer=old.sha(Path(__file__)),
        enrollment=old.sha(OUT / "enrollment.json"),
        nativeLabels=old.sha(annotation) if annotation.exists() else None,
    )
    corpus.save(OUT / "training.json", card)
    print(
        "Trained termination head",
        {
            k: v
            for k, v in card.items()
            if k not in ("roofIds", "source", "trainer", "weights", "enrollment", "nativeLabels")
        },
        flush=True,
    )


if __name__ == "__main__":
    fit()
