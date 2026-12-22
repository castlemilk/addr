"""Counterfactual eaves. Test if the apparent join actually looks like a terminal."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely import Polygon

from . import freeze_stepped_eaves as run
from .train_stepped_eaves import OUT, bank, losses, manifest, model, read, save


def compare(p, rgb, g, rects, weights):
    """Check the inward strip at both ends with the same fitted model and offsets."""
    a = np.asarray(rects)
    v = model.unit(a[:, 1] - a[:, 0])
    u = model.unit(a[:, 3] - a[:, 0])
    # Strip width never depends on crop size or a roof's coordinates.
    w = model.mag(a[:, 3] - a[:, 0])
    starts = a[:, [0, 1], :]
    offsets = np.array([-0.25, 0.0, 0.25])
    end = starts[:, :, None, :] + v[:, None, None, :] * offsets[None, None, :, None] / g
    front = end.reshape(-1, 2)
    u = np.repeat(u, 6, axis=0)
    v = np.repeat(v, 6, axis=0)
    w = np.repeat(w, 6)
    inner = front - 1.25 * v / g
    strips = model.rectangles(inner, u, v, 0.08 * w, 0.92 * w, 1.25 / g)
    ok = (
        ((strips >= 1.3 / g) & (strips < np.array(rgb.shape[1::-1]) - 1.3 / g))
        .all((1, 2))
        .reshape(len(a), -1)
        .all(1)
    )
    f = model.describe(rgb, g, strips)
    inside, stop = (model.expit(model.logits(f, h)).reshape(len(a), 2, 3) for h in weights)
    old = stop[:, 0].max(1)
    new = stop[:, 1].max(1)
    support = inside.min((1, 2))
    out = new * (1 - old) * support
    return np.column_stack([old, new, support, np.where(ok, out, 0)])


def calibrate_one(job):
    idx, r = job
    p, low, rgb, g, seed = bank.survey(r)
    out = []
    for kind, q in [("clean", p)] + [(k, u) for k, u in losses(p, g, seed) if k == "wing"]:
        opts, x = model.details(q, rgb, g, [], run.heads)
        if not opts:
            continue
        rank = model.expit(model.logits(x, run.ranker))
        routes, paths = model.decide(x, rank)
        choice = routes.get("rank")
        # Score the single rank winner plus the first trial's fallback.
        for i in sorted(set(j for j in (choice, routes.get("trial")) if j is not None)):
            a = opts[i]
            patch = Polygon(a["rect"])
            covered = patch.intersection(p.difference(q)).area
            frac = covered / patch.area
            recall = covered / max(p.difference(q).area, 1e-5)
            overlap = patch.intersection(low).area / patch.area if low is not None else 0
            out.append(
                dict(
                    idx=idx,
                    case=kind,
                    primary=choice == i,
                    route=paths[0] if routes.get("trial") == i else "rank",
                    purity=frac,
                    recall=recall,
                    other=overlap,
                    strength=float(rank[i]),
                    test=compare(q, rgb, g, [a["rect"]], run.heads)[0].tolist(),
                )
            )
    return out


def reserve():
    rows = bank.roster("repeat")
    ids = []
    from shapely.geometry import shape

    bad = []
    for i, (_, row) in enumerate(rows):
        layout = row["reference"]
        if layout["policy"] not in ("intact", "separate"):
            continue
        p = shape(layout["levels"][0]["outline"])
        if p.interiors or not p.is_valid or p.area * row["input"]["metresPerPixel"] ** 2 < 30:
            bad.append(i)
        else:
            ids.append(i)
    cohort = manifest([rows[i] for i in ids])
    prior = read(OUT / "splits.json")
    for j in range(3):
        if {v[j] for v in cohort} & {v[j] for g in prior.values() for v in g}:
            raise ValueError("Reused building, sheet or image")
    save(
        OUT / "replication.json",
        dict(eligible=ids, excluded=bad, manifest=cohort, other=len(rows) - len(ids) - len(bad)),
    )


def calibrate():
    if run.signature() != read(run.LOCK):
        raise ValueError("Stale trial")
    reserve()
    with ProcessPoolExecutor(5, initializer=run.init) as pool:
        rows = [
            row
            for part in pool.map(calibrate_one, run.cal.tasks("calibration"), chunksize=8)
            for row in part
        ]
    save(OUT / "countercheck.json", rows)
    print(len(rows), "checked", flush=True)


if __name__ == "__main__":
    calibrate()
