"""Audit photo displacement. Review only. The model never reads this file or these results."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely import Polygon

from .. import roof_photo_alignment as alignment
from . import mooroolbark_vicmap_corpus as vic
from .collect_eave_shadow_join import OUT, archive, digest, old, read, save


def mode(a, b, indices, g):
    x, y = a[indices], b[indices]
    if len(x) < 4:
        return dict(n=len(x), status="few")
    diff = (y - x) * g
    support = np.linalg.norm(diff[:, None] - diff[None, :], axis=-1) < 0.34
    best = support[np.argmax(support.sum(1))]
    delta = np.median(diff[best], axis=0)
    close = np.linalg.norm(diff - delta, axis=1) < 0.34
    area = cv2.contourArea(cv2.convexHull(x[close])) * g * g
    ok = close.sum() >= 4 and close.mean() >= 0.5 and area >= 3
    return dict(
        n=len(x),
        inliers=int(close.sum()),
        m2=round(area, 2),
        status="supported" if ok else "uncertain",
        delta=delta.round(3).tolist(),
        length=round(float(np.linalg.norm(delta)), 3),
    )


def matches(src, rgb, allowed, p, g):
    detector = cv2.SIFT_create(contrastThreshold=0.022)

    def features(a, mask=None):
        k, d = detector.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), mask)
        return np.asarray([z.pt for z in k]), d

    a, x = features(src, allowed)
    b, y = features(rgb)
    if x is None or y is None or min(len(x), len(y)) < 2:
        return dict(status="few features")

    def pair(u, v):
        return {
            (i.queryIdx, i.trainIdx)
            for i, j in cv2.BFMatcher().knnMatch(u, v, k=2)
            if i.distance < 0.83 * j.distance
        }

    pairs = pair(x, y) & {(j, i) for i, j in pair(y, x)}
    if len(pairs) < 4:
        return dict(status="few matches")
    i, j = np.array(sorted(pairs)).T
    a, b = a[i].astype("f4"), b[j].astype("f4")
    # Multiple orientations of the same keypoint do not constitute separate votes.
    _, take = np.unique(np.rint(a), axis=0, return_index=True)
    a, b = a[take], b[take]
    contour = np.asarray(p.exterior.coords, dtype="f4")
    distance = g * np.asarray([cv2.pointPolygonTest(contour, tuple(pt), True) for pt in a])
    return dict(
        full=mode(a, b, distance > -1e5, g),
        roof=mode(a, b, distance > -0.2, g),
        surround=mode(a, b, distance < -1, g),
    )


def check(r, x, frame, scene):
    folder = Path("data/scenes") / x["scene"]
    path = folder / (x["sourceFrame"] + ".png")
    if not path.is_file():
        return dict(status="No source file")
    if digest(path) != x["sourceFrame"] or r["sha"] != frame["chipSha256"]:
        raise ValueError("Unbound image")
    origin = frame["bounds"][:2]
    if np.any(np.array(origin) + frame["offset"] != x["bounds"][:2]):
        raise ValueError("Wrong native origin")
    target = archive.prior.archive.parts.PREV / frame["src"]
    if digest(target) != r["sha"]:
        raise ValueError("Original changed")
    rgb = np.asarray(Image.open(target).convert("RGB"))
    src = np.asarray(Image.open(path).convert("RGB"))
    sample = np.array([[0.0, 0.0], [800.0, 0.0], [0.0, 800.0]])
    xy = vic.world(sample, scene) - origin
    mat = cv2.getAffineTransform(sample.astype("f4"), xy.astype("f4"))
    size = tuple(rgb.shape[1::-1])
    aligned = cv2.warpAffine(src, mat, size)
    available = cv2.warpAffine(np.full(src.shape[:2], 255, np.uint8), mat, size)
    available = cv2.erode(available, np.ones((15, 15), np.uint8))
    p = Polygon(r["after"], r["holes"])
    g = r["g"]
    v = matches(aligned, rgb, available, p, g)
    _, normals, lengths, b, _, d, margin, halves = alignment.diagnostics(p, rgb, g)
    residual = np.abs(normals @ d - b["off"])
    strong = (residual <= 0.32) & (lengths > 1.35) & (b["peak"] > 0.28)
    pair = (normals @ normals.T < -0.93) & strong[:, None] & strong[None, :]
    axis = normals[pair.any(axis=1)]
    two = bool(len(axis) and np.min(abs(axis @ axis.T)) < 0.60)
    result = dict(
        delta=d.round(3).tolist(),
        halves=round(float(halves), 3),
        two=two,
        sides=int(strong.sum()),
        edges=len(lengths),
        matches=v,
        transform=mat.tolist(),
        source=x["sourceFrame"],
        sha=r["sha"],
        g=g,
        supportedLength=round(float(lengths[strong].sum() / lengths.sum()), 3),
    )
    roof = v.get("roof", {})
    if roof.get("status") == "supported":
        same = np.linalg.norm(d - roof["delta"]) < 0.35
        result["status"] = "corroborated" if same and roof["length"] > 0.35 else "different"
    else:
        result["status"] = "unresolved"
    return result


def run():
    cv2.setNumThreads(1)
    items = archive.prior.run.supervisor.guides.first_rows()
    book = read(archive.prior.archive.parts.PREV / "predictions.json")["rows"]
    x = {row["id"]: row for row in read(archive.prior.score.LOCAL / "local-inputs.json")}
    results = {}
    for r in read(old.LOCAL):
        if r["frame"] != "shift":
            continue
        k = r["code"]
        base = items[k]["metadata"]["addr"]["base"]
        frame = vic.frame(x[k]["scene"], base["modelSignature"], x[k]["sourceFrame"])
        results[k] = check(r, x[k], book[k]["frame"], frame)
    save(OUT / "registration.json", results)
    print(len(results))


if __name__ == "__main__":
    run()
