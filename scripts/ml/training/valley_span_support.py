"""Use training-only surveyed planes to teach the visual difference between part and all of a valley."""

import numpy as np

from .. import valley_full_span as model


def targets(lines, truth):
    lines = np.asarray(lines)
    if not len(truth):
        return np.zeros((len(lines), 2), int)
    ref = np.asarray(truth)
    length, axes, normals = model.directions(ref)
    _, direction, _ = model.directions(lines)
    angles = abs(direction @ axes.T) >= np.cos(np.deg2rad(10))
    stations = (
        lines[:, :1] + (lines[:, 1:] - lines[:, :1]) * np.linspace(0.025, 0.975, 21)[None, :, None]
    )
    offset = stations[:, :, None] - ref[None, None, :, 0]
    s = (offset * axes).sum(-1)
    d = abs((offset * normals).sum(-1))
    frac = ((s >= 0) & (s <= length) & (d <= 0.5)).mean(1)
    ends = np.minimum(
        np.linalg.norm(lines[:, None] - ref, axis=-1).max(2),
        np.linalg.norm(lines[:, None] - ref[:, ::-1], axis=-1).max(2),
    )
    return np.column_stack(
        [((frac >= 0.70) & angles).any(1), ((ends <= 0.6) & angles).any(1)]
    ).astype(int)


def examples(surface, refs, candidates, rng):
    truth = (np.asarray(refs["valley"]).reshape(-1, 2, 2) * surface.g).tolist()
    rays = [np.array(q["points"]) * surface.g for q in candidates]
    rays.extend(surface.lines.values())
    if len(rays) > 72:
        rays = [rays[i] for i in rng.choice(len(rays), 72, replace=False)]
    for q in candidates:
        if q["family"] != "extend":
            continue
        a, b = (np.array(q[k]) * surface.g for k in ("previous", "points"))
        for j in (0, 1):
            if np.linalg.norm(a[j] - b[j]) > 0.3:
                rays.append(np.stack((a[j], b[j])))
    for kind in ("valley", "hip", "ridge"):
        arr = np.asarray(refs[kind]).reshape(-1, 2, 2) * surface.g
        if kind != "valley" and len(arr) > 8:
            arr = arr[rng.choice(len(arr), 8, replace=False)]
        for p in arr:
            u, length = model.continuity.unit(p)
            n = model.continuity.perpendicular(u)
            if length < 1.1:
                continue
            rays.append(p)
            for _ in range(6 if kind == "valley" else 3):
                shorter = rng.uniform(0.18, 0.85)
                start = rng.uniform(0, 1 - shorter)
                rays.append(p[0] + np.array([[start], [start + shorter]]) * length * u)
            if kind == "valley":
                for interval in ((-0.85, -0.45), (-0.35, -0.08), (0.08, 0.35), (0.45, 0.85)):
                    rays.append(
                        p + rng.uniform(*interval) * n + rng.uniform(-0.22, 0.22, (2, 1)) * u
                    )
                # Same alignment, too short at one end, or too long beyond a real junction.
                for start, stop in ((0.10, 1.0), (0.0, 0.88), (-0.25, 1.0), (0.0, 1.27)):
                    rays.append(p[0] + np.array([[start], [stop]]) * length * u)
    unique = list(
        dict.fromkeys(model.line_key(p) for p in rays if np.linalg.norm(p[1] - p[0]) >= 0.28)
    )
    if not unique:
        return [], []
    lines = np.asarray(unique)
    return surface.evidence_for(lines).astype(np.float32).tolist(), targets(lines, truth).tolist()
