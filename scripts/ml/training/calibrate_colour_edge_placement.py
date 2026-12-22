"""Calibrate the paired-end decision using natural creases on two independent Bern areas."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import translate

from .. import colour_edge_junctions as model
from .. import colour_edge_refit as fit
from ..roof_terrace_evidence import RoofImage
from .calibrate_colour_edge_junctions import weights
from .roof_face_labels import swiss_lines
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import reference_pairs
from .train_colour_edge_junctions import WORK, targets
from .train_intersecting_pitches import splits
from .train_valley_junctions import PRIMARY, registered_roofs, training_tiles


def observations(job):
    uid, region, rgb, outline, g, refs = job
    cv2.setNumThreads(1)
    view = RoofImage(Image.fromarray(rgb), outline, g)
    ctx = model.Evidence(outline, g, [view])
    image_edges = model.wings.image_edges(view, g)
    raw = model.wings.candidates(model.wings.scene_geometry(outline, g, [view]))
    raw = np.concatenate([raw, ctx.corner_spans(image_edges.reshape(-1, 2))])
    if not len(raw):
        return []
    orig = read(WORK / "placement.json")
    file = model.MODEL.with_name(model.VERSION + "-placement.npz")
    if digest(file) != orig["weights"]:
        raise ValueError("Placement weights changed")
    with np.load(file) as z:
        head = dict(z)
    data = []
    for ref in refs:
        y = targets(raw, ref[None])
        ix = np.flatnonzero(y[:, 0] > 0.65)
        if not len(ix):
            continue
        valid = raw[ix]
        scores = model.strength(model.estimates(ctx.describe(valid), weights()))
        offered = []
        for i in np.argsort(-scores, kind="stable"):
            p = valid[i]
            if any(
                min(np.linalg.norm(p - v, axis=1).max() for v in (q, q[::-1])) < 0.28
                for q in offered
            ):
                continue
            offered.append(p)
            if len(offered) == 5:
                break
        length = np.linalg.norm(ref[1] - ref[0])
        axis = (ref[1] - ref[0]) / length

        def accuracy(p, ref=ref, axis=axis):
            err = min((np.linalg.norm(p - a, axis=1) for a in (ref, ref[::-1])), key=max)
            cosine = abs(((p[1] - p[0]) / np.linalg.norm(p[1] - p[0])) @ axis).clip(0, 1)
            return np.array(
                [
                    err.max(),
                    err.mean(),
                    np.degrees(np.arccos(cosine)),
                    float(not reference_pairs([p], [ref])[0, 0]),
                ]
            )

        for p in offered:
            pair = fit.pair(p, ctx, weights())
            if pair is None:
                continue
            prior, colour, x = pair
            # A free photographed crease may also use its original drawing as the first member.
            gain = fit.prefer(x, head)[0]
            choices, features = fit.junction_pairs(prior, colour, x, gain)
            data.append(
                dict(
                    roof=uid,
                    area=region,
                    features=features.tolist(),
                    delta=[(accuracy(prior) - accuracy(q)).tolist() for q in choices],
                )
            )
    return data


def main():
    catalogue = splits()
    known = {r["id"] for rows in catalogue.values() for r in rows}
    keys = {r["spatialGroup"] for rows in catalogue.values() for r in rows}
    jobs = []
    for tile, spec in training_tiles().items():
        if spec["split"] != "val":
            continue
        if tile in keys:
            raise ValueError("Bern area overlaps the roof catalogue")
        tile_jobs = []
        for uid, photo, roof, g, shift, tri in registered_roofs(PRIMARY, tile, spec, fine=True):
            marks = np.array(swiss_lines(tri, g, shift)["valley"]).reshape(-1, 2, 2)
            if not len(marks):
                continue
            if uid in known:
                raise ValueError("Bern roof overlaps the scored or fitting sets")
            xy = np.asarray(roof.bounds).reshape(2, 2)
            lo = np.maximum(np.floor(xy[0]).astype(int) - 15, 0)
            hi = np.minimum(np.ceil(xy[1]).astype(int) + 16, photo.size)
            if min(hi - lo) < 8:
                continue
            tile_jobs.append(
                (
                    uid,
                    tile,
                    np.array(photo.crop((*lo, *hi)).convert("RGB")),
                    translate(roof, xoff=-lo[0], yoff=-lo[1]),
                    g,
                    (marks - lo) * g,
                )
            )
        jobs.extend(
            sorted(
                tile_jobs, key=lambda x: hashlib.sha256(("photo-stops/" + x[0]).encode()).digest()
            )[:96]
        )
    with ProcessPoolExecutor(7) as pool:
        observations_ = [e for block in pool.map(observations, jobs, chunksize=3) for e in block]
    opts = [-0.12, -0.08, -0.06, -0.04, -0.025, -0.015, -0.005, 0, 0.015, 0.04, 0.08, 0.15, 2.0]
    regions = sorted({q["area"] for q in observations_})

    from sklearn.ensemble import ExtraTreesRegressor

    from .fit_roof_shapes import arrays

    x = np.stack([r["features"] for r in observations_])
    delta = np.stack([r["delta"] for r in observations_])
    region = np.array([r["area"] for r in observations_])
    uid = np.array([r["roof"] for r in observations_])
    _, inv, counts = np.unique(uid, return_inverse=True, return_counts=True)
    scores = np.zeros(x.shape[:2])
    for hold in [*regions, "release"]:
        ix = region != hold
        reg = ExtraTreesRegressor(
            n_estimators=80,
            max_depth=9,
            min_samples_leaf=10,
            max_features=0.85,
            n_jobs=6,
            random_state=58499,
        )
        xx = x[ix].reshape(-1, x.shape[-1])
        y = delta[ix].reshape(-1, 4) / [1, 1, 10, 1]
        reg.fit(
            xx, y.clip(-1.7, 1.7), sample_weight=np.repeat(1 / np.sqrt(counts[inv[ix]]), x.shape[1])
        )
        packed = arrays(reg)
        if hold == "release":
            file = model.MODEL.with_name(model.VERSION + "-natural-stops.npz")
            np.savez_compressed(file, **packed)
        else:
            scores[~ix] = fit.prefer(x[~ix].reshape(-1, x.shape[-1]), packed).reshape(
                -1, x.shape[1]
            )
    variants = []
    ix = np.arange(len(x))
    for mode in ("along", "free"):
        which = np.array([fit.best_pair(s, mode) for s in scores])
        value = scores[ix, which]
        d = delta[ix, which]
        for t in opts:
            keep = value >= t
            by = {k: d[(region == k) & keep].sum(0) for k in regions}
            # Small floating point angle changes for projected collinear stops are zero.
            if all(np.min(r) >= -1.0e-4 for r in by.values()):
                variants.append((d[keep].sum(0), mode, t, int(keep.sum()), by))

    def utility(v):
        a = v[0]
        return a[0] + 0.45 * a[1] + 0.08 * a[2] + 0.95 * a[3]

    best, mode, t, changed, by = max(variants, key=utility)
    result = dict(
        areas=regions,
        roofs=len(set(uid)),
        pairs=len(x),
        alternatives=int(np.prod(x.shape[:2])),
        mode=mode,
        threshold=t,
        weights=digest(file),
        selectedPairs=changed,
        selected=best.round(3).tolist(),
        heldArea={k: v.round(3).tolist() for k, v in by.items()},
        naturalPairRoster=[j[0] for j in jobs],
    )
    write(WORK / "natural-placement.json", result)
    print({k: v for k, v in result.items() if k not in ("gains", "naturalPairRoster")}, flush=True)


if __name__ == "__main__":
    main()
