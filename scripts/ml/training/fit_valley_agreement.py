"""Fit the two narrowly conditioned operating points on disjoint development roofs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import first_valley_junctions as first
from .. import roof_valley_selection as model
from ..adjacent_crest_valleys import offset
from ..roof_shape_model import estimates
from . import first_valley_sources as data
from .terrace_rim_learning import reference_pairs
from .train_valley_selection import CANDIDATE, WORK
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import read, write


def matched_views(r):
    # Leave one labelled outside corner out of the outline. Its unmodified aerial is
    # observed again with the complete eave; no human data enters the camera in either pass.
    import hashlib

    from shapely.geometry.polygon import orient

    uid, g = r["id"], r["metresPerPixel"]
    with np.load(data.WORK / "bank/train" / (uid + ".npz")) as f:
        bank = {k: f[k] for k in ("p", "x", "through")}
    original, feat = model.junction_options(bank)
    if not len(original):
        return []
    truth = survey_lines(r, "valley")
    hits = reference_pairs(original, truth).any(1)
    if not hits.any():
        return []
    roof = orient(Polygon(r["eave"]["ring"], r["eave"]["holes"]))
    ring = np.asarray(roof.exterior.coords[:-1])
    if not 4 <= len(ring) <= 32:
        return []
    perm = np.random.default_rng(
        int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "little")
    ).permutation(len(ring))
    clipped = None
    for i in perm:
        pt = ring[i]
        a, b = ring[i - 1] - pt, ring[(i + 1) % len(ring)] - pt
        sizes = np.linalg.norm([a, b], axis=1)
        if min(sizes) * g < 2 or a[0] * b[1] - a[1] * b[0] >= 0:
            continue
        cut = np.minimum(sizes * 0.48, 2.3 / g)
        rim = np.vstack(
            [ring[:i], pt + a * cut[0] / sizes[0], pt + b * cut[1] / sizes[1], ring[i + 1 :]]
        )
        other = Polygon(rim, roof.interiors)
        if other.is_valid and roof.area * 0.75 < other.area < roof.area * 0.999:
            clipped = other
            break
    if clipped is None:
        return []
    with Image.open(r["image"]["path"]) as im:
        p, x, th = first.observe(im, clipped, g)
    alt, alt_feat = model.junction_options(dict(p=p, x=x, through=th))
    if not len(alt):
        return []
    alt_hit = reference_pairs(alt, truth)
    whole_hit = reference_pairs(original, truth)
    with np.load(WORK / "junction-weights.npz") as head:
        original_score = estimates(feat, head)[:, 0]
        alternate_score = estimates(alt_feat, head)[:, 0]
    found = []
    for i in np.flatnonzero(hits):
        same = alt_hit[:, whole_hit[i]].any(1)
        if same.any():
            ids = np.flatnonzero(same)
            gap, j = min((offset(original[i], alt[j]), j) for j in ids)
            found.append([gap, abs(original_score[i] - alternate_score[j])])
    return found


def fit():
    card = read(CANDIDATE)
    with np.load(WORK / "train-bay.npz") as d:
        x, y, groups = d["x"], d["y"], d["groups"]
    rect = x[:, 10] >= 0.975
    score = model.bank_symmetry(x)
    # Score by physical roof so a warehouse with many repeating bays has one vote.
    # For these fully rectangular banks, use the lowest cutoff achieving the best
    # roof-balanced F0.5. Intermediate thresholds represent the gap between observed scores.
    values = np.unique(np.round(score[rect], 5))
    thresholds = (values[:-1] + values[1:]) / 2
    options = []
    for t in thresholds:
        quality = []
        for group in np.unique(groups[rect]):
            ii = rect & (groups == group)
            yy = y[ii]
            keep = score[ii] >= t
            tp = (yy & keep).sum()
            fp = (~yy & keep).sum()
            fn = (yy & ~keep).sum()
            quality.append(1.25 * tp / max(1.25 * tp + fp + 0.25 * fn, 1))
        options.append((np.mean(quality), t))
    _, cut = max(options, key=lambda v: (v[0], -v[1]))
    positive = y & rect & (score >= cut)
    with np.load(WORK / "calibration-bay.npz") as d:
        cal = d["x"][:, 10] >= 0.975
    card["rectangularBank"] = dict(
        cut=float(cut),
        minimumFill=0.975,
        trainRoofs=int(len(np.unique(groups[rect]))),
        examples=int(rect.sum()),
        acceptedPairs=int(positive.sum()),
        falsePairs=int((~y & rect & (score >= cut)).sum()),
        calibrationPairs=int(cal.sum()),
    )
    cases = data.population("train")
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        paired = list(pool.map(matched_views, cases, chunksize=8))
    gaps = np.asarray([d[0] for values in paired for d in values])
    # Requiring agreement within the upper quartile of empirically repeatable endpoints
    # also caps the allowed drift at half the benchmark's 0.5 m matching tolerance.
    resolution = float(np.clip(np.quantile(gaps, 0.75), 0.125, 0.25))
    with (
        np.load(WORK / "calibration-junction.npz") as d,
        np.load(WORK / "junction-weights.npz") as head,
    ):
        probability = estimates(d["x"], head)[:, 0]
        matches = d["y"].astype(bool)
        floor = float(np.min(probability[matches]))
        calibration_hits = int(matches.sum())
    # These are two fits to the same photograph. Estimate the typical score variation
    # between corresponding endpoints without treating the observations as independent.
    variation = [
        np.median([v[1] for v in batch if v[0] <= resolution])
        for batch in paired
        if any(v[0] <= resolution for v in batch)
    ]
    half_range = float(np.median(variation) / 2)
    card["repeatedJunction"] = dict(
        endpointToleranceM=resolution,
        minimumScore=max(0.0, floor - half_range),
        singleViewFloor=floor,
        halfRepeatScoreRange=half_range,
        matchedCandidatePairs=len(gaps),
        trainingRoofs=sum(bool(v) for v in paired),
        calibrationMatchedNominations=calibration_hits,
    )
    write(CANDIDATE, card)
    print(card["rectangularBank"], card["repeatedJunction"], flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    fit()
