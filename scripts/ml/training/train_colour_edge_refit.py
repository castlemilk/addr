"""Learn when the native colour maximum improves both ends on separate roof regions."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import colour_edge_junctions as model
from .. import colour_edge_refit as pair
from .calibrate_colour_edge_junctions import weights
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_colour_edge_junctions import WORK
from .train_intersecting_pitches import splits
from .train_wing_valley_spans import survey_lines


def example(row):
    cv2.setNumThreads(1)
    ref = survey_lines(row, "valley")
    if not len(ref):
        return None
    roof, g, _, _, views = photographed(row)
    ctx = model.Evidence(roof, g, views)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:8], "little")
    )
    obs = []
    for t in ref:
        length = np.linalg.norm(t[1] - t[0])
        if not 1.1 < length < 22:
            continue
        axis = (t[1] - t[0]) / length
        n = axis[::-1] * [-1, 1]
        for _ in range(12):
            angle = np.deg2rad(rng.uniform(-13, 13))
            direction = axis * np.cos(angle) + n * np.sin(angle)
            span = (
                t.mean(0)
                + n * rng.uniform(-0.34, 0.34)
                + direction[:, None].T
                * (np.array([-0.5, 0.5]) * length + rng.uniform(-0.65, 0.65, 2))[:, None]
            )
            trial = pair.pair(span, ctx, weights())
            if trial is None:
                continue
            a, b, x = trial

            def error(p, t=t, axis=axis):
                d = min((np.linalg.norm(p - q, axis=1) for q in (t, t[::-1])), key=max)
                angle = np.degrees(
                    np.arccos(abs(((p[1] - p[0]) / np.linalg.norm(p[1] - p[0])) @ axis).clip(0, 1))
                )
                return np.array(
                    [d.max(), d.mean(), angle / 10.0, float(not reference_pairs([p], [t])[0, 0])]
                )

            obs.append((x, error(a) - error(b)))
    return (row["spatialGroup"], obs) if obs else None


def main():
    rows = [r for r in splits()["train"] if any(q["kind"] == "valley" for q in r["internalLines"])]
    with ProcessPoolExecutor(7) as p:
        cases = [r for r in p.map(example, rows, chunksize=2) if r]
    x = np.stack([a for _, items in cases for a, b in items])
    y = np.stack([b for _, items in cases for a, b in items])
    regions = np.array([group for group, items in cases for _ in items])
    out = np.zeros(len(x))
    # Cross-validation is by area. Three adjoining Bern tiles use one shared fold.
    block = np.array(
        ["western cluster" if k in ("2611-1267", "2612-1267", "2613-1266") else k for k in regions]
    )
    for region in [*sorted(set(block)), "release"]:
        use = block != region
        reg = ExtraTreesRegressor(
            n_estimators=72,
            max_depth=8,
            min_samples_leaf=7,
            max_features=0.8,
            n_jobs=6,
            random_state=62501,
        )
        reg.fit(x[use], y[use].clip(-1.5, 1.5))
        head = arrays(reg)
        if region == "release":
            dest = model.MODEL.with_name(model.VERSION + "-placement.npz")
            np.savez_compressed(dest, **head)
        else:
            out[~use] = pair.prefer(x[~use], head)
    opts = np.array([-0.06, -0.03, 0, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20, 2.0])
    totals = np.array([y[out >= t].sum(0) for t in opts])
    valid = [i for i, v in enumerate(totals) if (v >= -1.0e-7).all()]
    best = max(
        valid,
        key=lambda i: totals[i, 0] + 0.4 * totals[i, 1] + 0.2 * totals[i, 2] + 0.5 * totals[i, 3],
    )
    result = dict(
        roofs=len(cases),
        pairs=len(x),
        areaGroups=len(set(block)),
        threshold=float(opts[best]),
        weights=digest(dest),
        thresholds=opts.tolist(),
        heldRegionReductions=totals.round(4).tolist(),
        selectedCases=int((out >= opts[best]).sum()),
    )
    write(WORK / "placement.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
