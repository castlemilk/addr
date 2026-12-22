"""A separate wider-search diagnostic on raw photo grids. Never changes scored results."""

from pathlib import Path

import numpy as np
from shapely import Polygon, union_all

from .. import roof_eave_evidence as model
from .. import roof_photo_alignment as optical
from . import freeze_eave_alternatives as trial
from .prepare_eave_alternatives import OUT, digest, read, save


def wider(p, rgb, g, near):
    box = model.frame(p, g, rgb.shape)
    if box is None or near is None:
        return
    xy, n, lens = box

    def measure(offset):
        return optical.inspect(optical.scan(rgb, g, *box, offset), n, lens)

    initial = measure(np.zeros(2))
    if initial["opposed"]:
        return
    proposals = []
    # Search from eight directions, then demand independent votes for the same
    # destination and support on the complete translated footprint.
    for theta in np.arange(8) * np.pi / 4:
        centre = 3.7 * np.array([np.cos(theta), np.sin(theta)])
        profiles = optical.scan(rgb, g, *box, centre)
        delta, margin, spread = optical.search(profiles, n, lens)
        offset = centre + delta
        if not 2.5 < np.linalg.norm(offset) < 5.5 or spread > 0.50:
            continue
        q = Polygon(xy + offset / g)
        if model.frame(q, g, rgb.shape) is None:
            continue
        fit = measure(offset)
        if fit["opposed"] and fit["sides"] == 4 and fit["support"] > initial["support"] + 0.15:
            proposals.append((offset, fit, q, margin))
    if not proposals:
        return
    vector, fit, shape, _ = max(proposals, key=lambda v: v[1]["support"])
    votes = sum(int(np.linalg.norm(v[0] - vector) < 0.45) for v in proposals)
    rivals = any(
        np.linalg.norm(v[0] - vector) > 0.7 and fit["support"] - v[1]["support"] < 0.08
        for v in proposals
    )
    union = union_all(near)
    added = shape.difference(p).intersection(union).area * g * g
    status = None
    if added > 0.01 or p.intersection(union).area * g * g > 1:
        status = "mapped conflict"
    elif votes < 2 or rivals:
        status = "ambiguous offset"
    return dict(
        shift=vector.round(3).tolist(),
        votes=votes,
        before=optical._evidence(initial),
        after=optical._evidence(fit),
        added=round(added, 3),
        blocked=status,
        proposal=None if status else np.array(shape.exterior.coords).tolist(),
    )


def main():
    trial.verify()
    if read(trial.LOCK) != trial.signature():
        raise ValueError("Different predictions")
    seen = []
    results = []
    for a, p, rgb, _z, near in trial.sample.sources():
        seen.append(a["code"])
        q = wider(p, rgb, trial.reserve.G, near)
        if q:
            results.append(dict(code=a["code"], uid=a["uid"], sha=a["sha"], **q))
    save(
        OUT / "wide.json",
        dict(checked=seen, source=digest(Path(__file__)), lock=digest(trial.LOCK), cases=results),
    )
    print([(r["code"], r["shift"], r["votes"], r["blocked"]) for r in results])


if __name__ == "__main__":
    main()
