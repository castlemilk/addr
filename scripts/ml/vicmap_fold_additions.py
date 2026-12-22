"""Recover supported missing branches on an existing graph with roof-shape and image evidence."""

import numpy as np
from shapely.geometry.polygon import orient

from . import valley_branches as branches
from . import vicmap_junction_folds as junction
from . import vicmap_long_folds as native

KINDS = native.KINDS


def skeletons(roof, g):
    records = []
    for tolerance in (0.28, 0.65, 1.05):
        simpler = orient(roof.simplify(tolerance / g, preserve_topology=True), sign=1)
        if simpler.geom_type != "Polygon" or simpler.is_empty:
            continue
        vertices = np.asarray(simpler.exterior.coords)[:-1]
        before = vertices - np.roll(vertices, 1, axis=0)
        after = np.roll(vertices, -1, axis=0) - vertices
        cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        edges = branches._skeleton(simpler, np.array(simpler.bounds[:2]), g)
        types = []
        for edge in edges:
            ds = np.linalg.norm(edge[:, None] - vertices, axis=2)
            match = np.argmin(ds)
            _, j = np.unravel_index(match, ds.shape)
            types.append(0 if ds.min() * g > 0.50 else (2 if cross[j] < 0 else 1))
        records.append((edges, np.asarray(types, dtype=int)))
    return records


def shape_features(paths, variants, g):
    """Consensus on span, class and extent across three physically plausible eave simplifications."""
    results = []
    for start in range(0, len(paths), 224):
        p = paths[start : start + 224]
        v = p[:, 1] - p[:, 0]
        size = np.linalg.norm(v, axis=1)
        u = v / np.maximum(size[:, None], 1e-6)
        n = u[:, ::-1] * [-1, 1]
        family = []
        for raw, types in variants:
            best = np.zeros((len(p), 3))
            if len(raw):
                vec = raw[:, 1] - raw[:, 0]
                edge_lengths = np.linalg.norm(vec, axis=1)
                direction = np.abs(u @ (vec / np.maximum(edge_lengths[:, None], 1e-6)).T)
                gap = abs(np.einsum("nkd,nd->nk", raw.mean(1)[None] - p.mean(1)[:, None], n)) * g
                proj = np.einsum("nkjd,nd->nkj", raw[None] - p[:, None, :1], u)
                ov = np.maximum(
                    0, np.minimum(size[:, None], proj.max(2)) - np.maximum(0, proj.min(2))
                )
                sim = (
                    np.exp(-0.5 * (gap / 0.5) ** 2)
                    * np.clip((direction - 0.94) / 0.06, 0, 1)
                    * ov
                    / np.maximum(size[:, None], edge_lengths[None]).clip(1e-6)
                )
                for k in range(3):
                    if (types == k).any():
                        best[:, k] = sim[:, types == k].max(1)
            family.append(best)
        stack = np.stack(family, axis=1) if family else np.zeros((len(p), 1, 3))
        results.append(np.concatenate([stack.max(1), stack.mean(1)], axis=1))
    return np.vstack(results).astype("float32") if results else np.empty((0, 6), "float32")


def deduplicate(base, paths, prob, ext, g, clean):
    n = len(base)
    if not clean:
        return list(range(n))
    score = np.array(
        [
            prob[i, 1 + KINDS.index(line["kind"])] * (0.55 + 0.45 * ext[i])
            for i, line in enumerate(base)
        ]
    )
    accepted = []
    length = np.linalg.norm(paths[:n, 1] - paths[:n, 0], axis=1) * g
    for i in np.argsort(-(score + 0.022 * np.minimum(length, 12)), kind="stable"):
        if any(
            junction.support.overlaps(paths[i], paths[j], 0.42 / g)
            and min(length[i], length[j]) > 0.64 * max(length[i], length[j])
            for j in accepted
        ):
            continue
        if any(
            junction.conflicts(paths[i], paths[j], g) and score[j] > score[i] + 0.09
            for j in accepted
        ):
            continue
        accepted.append(int(i))
    return accepted


def draw(base, paths, prob, ext, g, surface, option):
    n = len(base)
    if not len(paths):
        return base
    keep = deduplicate(base, paths, prob, ext, g, option["clean"])
    if not base and surface < option["pitched"]:
        return []
    k = prob[:, 1:].argmax(1)
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    value = (
        prob[np.arange(len(paths)), k + 1]
        * (0.5 + 0.5 * np.clip(ext, 0, 1))
        * (1 + 0.25 * np.minimum(length, 14) / 14)
    )
    old_score = {i: prob[i, 1 + KINDS.index(base[i]["kind"])] * (0.5 + 0.5 * ext[i]) for i in keep}
    choices = np.arange(n, len(paths))
    choices = choices[np.argsort(-value[n:], kind="stable")]
    additions = 0
    for i in choices:
        if value[i] < option["add"] or additions == option["maxNew"]:
            break
        if length[i] < 1.3:
            continue
        clashes = [j for j in keep if junction.conflicts(paths[i], paths[j], g)]
        if clashes:
            if not option["replace"] or any(j >= n for j in clashes):
                continue
            if any(
                junction.support.overlaps(paths[i], paths[j], 0.45 / g)
                and (base[j]["kind"] == KINDS[k[i]] or length[i] < 0.80 * length[j])
                for j in clashes
            ):
                continue
            if value[i] < max(old_score[j] for j in clashes) + option["margin"]:
                continue
            keep = [j for j in keep if j not in clashes]
        keep.append(int(i))
        additions += 1
    return [
        base[i]
        if i < n
        else dict(
            kind=KINDS[k[i]],
            points=paths[i].round(5).tolist(),
            score=round(float(value[i]), 5),
            source="learned native fold addition",
        )
        for i in keep
    ]
