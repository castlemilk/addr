"""Learn a score for complete eaves on development tiles and calibrate on separate tiles."""

from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from shapely import Polygon, from_wkt

from .. import roof_oblique_detector as detector
from .collect_oblique_eaves import DEV, choices, previous, stamps
from .oblique_examples import extra, versions
from .reserve_oblique_roofs import OUT, digest, prev, write


def examples(g):
    if g not in DEV:
        raise ValueError("Development only")
    rows, _ = previous(g)
    labels = {t: prev.labels(t, v) for t, v, *_ in prev.manifest(g)}
    for i, data in choices(g).items():
        r = rows[i]
        t = labels[r["tile"]][r["key"]]
        if r["uid"] != t["uid"] or r["uid"] != data["uid"]:
            raise ValueError("Bad pairing")
        if t["kind"] != "level":
            continue
        missing = from_wkt(t["reference"]).difference(from_wkt(r["p"]))
        a = data["choices"]
        overlap = []
        for x in a:
            poly = Polygon(x["ring"])
            hit = missing.intersection(poly).area
            overlap.append(hit / (missing.area + poly.area - hit))
        if max(overlap) > 0.15:
            yield dict(uid=r["uid"], tile=r["tile"], obs=a, y=np.array(overlap))


def train(rows):
    # Pairwise, within the same building. A large roof with many alternatives
    # has the same total weight as a smaller, tightly constrained section.
    x, y = [], []
    for r in rows:
        f = detector.features(r["obs"])
        r["y"] = np.array(r["y"])
        scale = np.sqrt(len(f))
        x.append((f - f.mean(0)) / scale)
        y.append((r["y"] - r["y"].mean()) / scale)
    # Non-negative weights regularised toward three-eave agreement.
    prior = np.zeros(x[0].shape[1])
    prior[0] = 0.45
    prior[1] = 0.12
    prior[2] = 0.10
    reg = 0.45
    coef, _ = nnls(np.vstack([*x, reg * np.eye(len(prior))]), np.hstack([*y, prior * reg]))
    # Cap the contribution of the learned residual. The survey sample
    # contains many parallel roofs and height drop alone favours them.
    initial = np.zeros_like(coef)
    initial[0] = 1.0
    return (0.55 * initial + 0.45 * coef / coef.sum()).tolist()


def calibration(rows, weights):
    for margin in [0.04, 0.07, 0.10, 0.14]:
        for floor in [0.47, 0.54, 0.61]:
            for rotation in [0.035, 0.065, 0.09]:
                w = dict(weights=weights, gain=margin, min=floor, rotate=rotation)
                delta = []
                for r in rows:
                    k = detector.rank(r["obs"], w)
                    if k is not None:
                        delta.append(r["y"][k] - r["y"][0])
                changes = np.asarray(delta)
                yield dict(
                    **w,
                    n=len(delta),
                    better=int(sum(changes > 0.005)),
                    worse=int(sum(changes < -0.005)),
                    net=float(changes.sum()),
                    utility=float(changes.sum() + 2 * np.minimum(changes, 0).sum()),
                )


def main():
    def unique(g):
        by_id = {r["uid"]: r for r in extra(g)}
        by_id.update({r["uid"]: r for r in examples(g)})
        return list(by_id.values())

    fit, val = (unique(g) for g in DEV)
    for field in ["uid", "tile"]:
        if set(r[field] for r in fit) & set(r[field] for r in val):
            raise ValueError("Shared roofs")
    weights = train(fit)
    grid = list(calibration(val, weights))
    best = max(grid, key=lambda r: (r["utility"], -r["worse"], r["rotate"], r["min"], r["gain"]))
    print(len(fit), len(val), best)
    write(
        OUT / "model.json",
        dict(
            **best,
            versions=detector.versions(),
            trainer=digest(Path(__file__)),
            sources={g: stamps(g) for g in DEV},
            extra=versions(),
            fitted=len(fit),
            calibration=len(val),
            grid=[{k: v for k, v in x.items() if k != "weights"} for x in grid],
        ),
    )


if __name__ == "__main__":
    main()
