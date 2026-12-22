"""Check an eave-to-eave platform against the heights of its two adjoining surface patches."""

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import split

from . import roof_local_terraces as local
from .roof_terrace_relief import Relief


def patches(roof, g, paths, sources, surface):
    relief = Relief(surface, roof, g)
    out, indices = [], []
    for i in np.flatnonzero((sources == 1) | (sources == 2)):
        path = paths[i]
        if max(roof.boundary.distance(Point(v)) * g for v in path) > 0.12:
            continue
        delta = path[1] - path[0]
        d = np.linalg.norm(delta)
        u = delta / d
        line = LineString([path[0] - 0.30 / g * u, path[1] + 0.30 / g * u])
        parts = sorted(split(roof, line).geoms, key=lambda a: a.area)
        if len(parts) != 2 or parts[0].area * g * g < 1.5:
            continue
        n = u[::-1] * [-1, 1]
        # The patches stop at the supplied eave. Off-roof ground or neighbouring
        # facades cannot serve as the low plane of a putative roof step.
        along = np.linspace(0.12, 0.88, 11)
        centre = path[:1] + along[:, None] * delta
        depth = np.array([0.42, 0.64, 0.85, 1.10, 1.38, 1.75, 2.15, 2.6])
        contacts = []
        for sign in (-1, 1):
            xy = centre[:, None] + sign * n[None, None] * depth[None, :, None] / g
            from shapely import contains_xy

            legal = contains_xy(roof, xy[:, :, 0], xy[:, :, 1])
            z = relief.sample(xy)
            inner = legal & np.isfinite(z)
            if inner[:, :4].sum() < 15:
                break
            # Estimate a plane with robust differences, then evaluate its height at the join.
            v = np.where(inner, z, np.nan)
            with np.errstate(invalid="ignore"):
                dz_depth = np.diff(v, axis=1) / np.diff(depth)
                across = (
                    np.nanmedian(dz_depth[:, :5][np.isfinite(dz_depth[:, :5])])
                    if np.isfinite(dz_depth[:, :5]).any()
                    else 0.0
                )
                d_along = np.diff(v[:, :5], axis=0) / (d * g * 0.76 / 10)
                longitudinal = (
                    np.nanmedian(d_along[np.isfinite(d_along)])
                    if np.isfinite(d_along).any()
                    else 0.0
                )
            base = v - across * depth[None] - longitudinal * (along[:, None] - 0.5) * d * g
            centres = np.nanmedian(base[np.isfinite(base)])
            resid = abs(base - centres)
            contacts.append(
                [
                    centres,
                    across,
                    np.hypot(across, longitudinal),
                    np.mean(resid[inner] < 0.24),
                    np.nanmedian(resid[inner]),
                    np.nanpercentile(resid[inner], 80),
                    inner.sum() / len(inner.ravel()),
                ]
            )
        if len(contacts) != 2:
            continue
        a, b = np.array(contacts)
        base = relief.features(path[None])[0]
        feat = [
            np.log1p(d * g),
            np.log1p(parts[0].area * g * g),
            parts[0].area / roof.area,
            abs(a[0] - b[0]),
            min(a[2], b[2]),
            max(a[2], b[2]),
            min(a[3], b[3]),
            max(a[3], b[3]),
            min(a[4], b[4]),
            max(a[4], b[4]),
            min(a[5], b[5]),
            max(a[5], b[5]),
            min(a[6], b[6]),
            abs(a[0] - b[0]) / (0.18 + a[4] + b[4]),
            *base,
        ]
        indices.append(i)
        out.append(feat)
    return np.array(indices, int), np.array(out, dtype=np.float32)


def scores(features, weights):
    return local.predict_head(features, weights, "platform")


def two_levels(x):
    # Sampling is inward from the actual eave; fit quality is assessed on each side.
    return (
        (x[:, 0] >= np.log1p(1.7))
        & (x[:, 3] > 0.42)
        & (x[:, 4] <= np.tan(np.deg2rad(6)))
        & (x[:, 5] <= np.tan(np.deg2rad(18)))
        & (x[:, 6] >= 0.75)
        & (x[:, 13] >= 2.0)
        & (x[:, 17] >= 0.75)
        & (x[:, 15] > 0.42)
    )


def seam_agreement(readers, paths):
    from . import roof_terrace_steps as terr
    from .roof_terrace_weights import probabilities, registered

    w = registered()[1]
    votes = np.stack(
        [
            probabilities("step", terr.features(r, (paths - r.origin) * r.scale), w)[:, 1]
            for r in readers
        ],
        axis=1,
    )
    return terr.rank_scores(votes)


def verified_scores(readers, roof, g, paths, sources, surface, card, weights):
    ix, values = patches(roof, g, paths, sources, surface)
    out = np.zeros(len(paths))
    if len(ix):
        confidence = scores(values, weights)
        keep = confidence >= card["platformCut"]
        out[ix[keep]] = confidence[keep]
        flat = two_levels(values)
        if flat.any():
            v = seam_agreement(readers, paths[ix[flat]])
            agreed = v >= card["agreementCut"]
            accepted = ix[flat][agreed]
            out[accepted] = np.maximum(out[accepted], v[agreed])
    return out
