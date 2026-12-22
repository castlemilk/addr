"""Review inter-capture offsets after prediction using photo features alone. No fold is moved."""

from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as train
from .audit_vicmap_long_folds import OUT


def patch_consensus(reference, target, mask, radius):
    """Four disjoint parts of the roof independently vote on cross-capture translation."""

    def features(a):
        gray = a.astype("float32") / 255
        smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
        shade = smooth - cv2.GaussianBlur(smooth, (0, 0), 4)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=0.18)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=0.18)
        return np.stack((shade, gx, gy), axis=2)

    a, b = features(reference), features(target)
    rows, cols = np.nonzero(mask)
    centre = np.array([np.median(cols), np.median(rows)])
    results = []
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        inside = (sx * (cols - centre[0]) >= 0) & (sy * (rows - centre[1]) >= 0)
        iy, ix = rows[inside], cols[inside]
        if len(ix) < 75:
            continue
        x0, y0 = int(min(ix)), int(min(iy))
        x1, y1 = int(max(ix)) + 1, int(max(iy)) + 1
        part = a[y0:y1, x0:x1]
        source = cv2.copyMakeBorder(b, radius, radius, radius, radius, cv2.BORDER_REFLECT)[
            y0 : y1 + 2 * radius, x0 : x1 + 2 * radius
        ]
        if not np.isfinite(part).all() or part.std() < 0.008:
            continue
        m = np.zeros(part.shape[:2], "uint8")
        m[iy - y0, ix - x0] = 255
        scores = cv2.matchTemplate(source, part, cv2.TM_CCORR_NORMED, mask=m)
        scores = np.nan_to_num(scores, nan=-1, neginf=-1, posinf=-1)
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        if min(x, y, scores.shape[1] - 1 - x, scores.shape[0] - 1 - y) == 0:
            continue
        results.append(
            dict(
                dx=int(x - radius),
                dy=int(y - radius),
                score=round(float(scores[y, x]), 3),
                atMapOrigin=round(float(scores[radius, radius]), 3),
            )
        )
    return results


def consensus_delta(displacements, tolerance):
    ds = np.asarray(displacements, float)
    if len(ds) == 0:
        return None, []
    votes = np.linalg.norm(ds[:, None] - ds[None, :], axis=2) <= tolerance
    ids = np.flatnonzero(votes[np.argmax(votes.sum(1))])
    centre = np.median(ds[ids], axis=0)
    ids = np.flatnonzero(np.linalg.norm(ds - centre, axis=1) <= tolerance)
    return np.median(ds[ids], axis=0), ids.tolist()


def measure(reference, target, ring, holes, g):
    mask = np.zeros(target.shape, "uint8")
    for q, v in [(ring, 255), *((h, 0) for h in holes)]:
        cv2.fillPoly(mask, [np.rint(q).astype("int32")], v)
    # Restrict the two checks to the selected roof. Allow a small apron in the target
    # so displacement near a roof end need not still be inside the original polygon.
    g = float(g)
    radius = int(round(4 / g))
    det = cv2.SIFT_create(contrastThreshold=0.013, edgeThreshold=12)
    ka, da = det.detectAndCompute(reference, mask)
    kb, db = det.detectAndCompute(
        target,
        cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)),
    )
    f = []
    if da is not None and db is not None and min(len(da), len(db)) >= 2:
        bf = cv2.BFMatcher()

        def ratio_matches(a, b):
            return {
                (p.queryIdx, p.trainIdx)
                for p, q in bf.knnMatch(a, b, k=2)
                if p.distance < 0.83 * q.distance
            }

        matches = sorted(ratio_matches(da, db) & {(j, i) for i, j in ratio_matches(db, da)})
        for i, j in matches:
            a = np.array(ka[i].pt)
            d = np.array(kb[j].pt) - a
            if np.linalg.norm(d) * g <= 4:
                f.append((a, d))
    t, ids = consensus_delta([d for _, d in f], 0.32 / g)
    footprint = Polygon(ring, holes)
    spread = 0
    if ids:
        pts = np.array([f[i][0] for i in ids])
        spread = float(np.linalg.norm(pts.max(0) - pts.min(0)) * g)
    q = patch_consensus(reference, target, mask, radius)
    q = [v for v in q if v["score"] > 0.28]
    u, qi = consensus_delta([[v["dx"], v["dy"]] for v in q], 0.44 / g)
    threshold = min(7.0, np.sqrt(footprint.area) * g * 0.50)
    strong = bool(
        t is not None
        and u is not None
        and len(ids) >= 6
        and len(qi) >= 3
        and spread >= threshold
        and np.linalg.norm(t - u) * g <= 0.5
    )
    offset = (t * g).round(3).tolist() if t is not None else None
    return dict(
        featureOffsetMetres=offset,
        featureCount=len(ids),
        uniquePairs=len(f),
        featureSpreadM=round(spread, 2),
        patchVotes=q,
        agreeingPatches=len(qi),
        patchOffsetMetres=(u * g).round(3).tolist() if u is not None else None,
        twoChecksAgree=strong,
        offsetM=round(float(np.linalg.norm(t) * g), 3) if strong else None,
    )


def run():
    cv2.setNumThreads(1)
    checks = {}
    refs = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    for _, row in train.enrollment()["human"]:
        uid = row["id"]
        ref = refs[uid]
        # The source photo is for this audit only. Training and inference use native Vicmap.
        source = Path(ref["image"]["path"])
        if old.sha(source) != row["frame"] or row["frame"] != ref["image"]["sha256"]:
            raise ValueError("Unexpected review photo")
        original = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        native = cv2.cvtColor(np.asarray(trial.image(row)), cv2.COLOR_RGB2GRAY)
        scene = corpus.frame(row["scene"], row["sourceSignature"], row["frame"])
        basis = np.array([[0, 0], [120, 0], [0, 120]], dtype="float32")
        dst = corpus.world(basis, scene) - row["bounds"][:2]
        affine = cv2.getAffineTransform(basis, dst.astype("float32"))
        registered = cv2.warpAffine(original, affine, (native.shape[1], native.shape[0]))
        checks[uid] = measure(registered, native, row["rings"][0], row["rings"][1:], row["g"])
    corpus.save(
        OUT / "capture-alignment.json",
        dict(
            protocol="Independent review-only image registration after all predictions were sealed. Consensus of roof-masked local landmarks and three of four quadrants of gradient correlation. Official labels and scores stay in their original map frame.",
            roofs=checks,
        ),
    )
    print(
        [
            (k, v["twoChecksAgree"], v["offsetM"], v["featureCount"], v["agreeingPatches"])
            for k, v in checks.items()
        ]
    )


if __name__ == "__main__":
    run()
