"""Predict a wider context layer without modifying the source drawing."""

import hashlib
from pathlib import Path

import numpy as np
from shapely import box
from shapely.affinity import translate

from .. import roof_extent_repairs as repair
from . import freeze_whole_eaves as first
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_whole_eaves import OUT, SEED, WORK, verify

PLAN = OUT / "context-split.json"
PRED = WORK / "context.json"
LOCK = OUT / "context-lock.json"


def reserve():
    base = verify()
    manifest = read(archive.GROUPS["holdout"].MANIFEST)["cases"]
    order = sorted(
        range(len(manifest)),
        key=lambda i: hashlib.sha256(str((manifest[i][0], SEED)).encode()).hexdigest(),
    )
    if order[:960] != base["evaluation"]["indices"]:
        raise ValueError("Different order")
    idx = order[960:1920]
    exclude = read(archive.HOLD)["groups"]
    previous = (
        exclude["train"]
        + exclude["calibration"]
        + exclude["local"]
        + [manifest[i] for i in order[:960]]
    )
    for pos in [0, 1, 2]:
        seen = {z[pos] for z in previous}
        if pos == 1:
            seen = {z[pos] for z in previous[:-960]}
        if any(manifest[i][pos] in seen for i in idx):
            raise ValueError("Split overlap")
    save(
        PLAN,
        dict(
            n=len(idx),
            indices=idx,
            prior=digest(OUT / "comparison.json"),
            manifest=digest(archive.GROUPS["holdout"].MANIFEST),
        ),
    )


def contacts(p, frame, eps=1.15):
    pts = np.asarray(p.exterior.coords)
    xy = np.asarray(frame.bounds).reshape(2, 2)
    a = np.abs(pts[:, None, :] - xy[None, :, :])
    span = repair.length(np.diff(pts, axis=0))
    return np.any((np.maximum(a[1:], a[:-1]) <= eps) & (span[:, None, None] >= 7.5))


def wider(p, frame, field, g):
    # A component must carry evidence past the capture limit and join a long section of eave.
    if not contacts(p, frame):
        return p
    mask = repair.silhouette(p, field[:, :, 0], g)
    q = p
    for blob in sorted(repair.parts(mask - frame), key=lambda b: -b.area):
        if not 1.0 <= blob.area * g * g or blob.area > 0.8 * p.area:
            continue
        reach = blob.boundary.intersection(p.boundary.buffer(1.25)).length
        if reach * g < 1.35:
            continue
        excess = blob.difference(frame.buffer(2.5))
        if excess.area < 0.34 * blob.area:
            continue
        v = field[:, :, 0][repair.mask(excess.convex_hull, field.shape) > 0]
        if not len(v) or v.mean() < 0.63:
            continue
        # Preserve the inside exactly. Bridge at most 1.4 pixels of rounding at the window.
        rim = blob.buffer(1.4, join_style=2).intersection(frame).intersection(p.buffer(1.45))
        next_q = q.union(blob).union(rim)
        if next_q.geom_type != "Polygon" or next_q.interiors or not next_q.is_valid:
            continue
        if next_q.area < 1.87 * p.area:
            q = next_q
    return q


def draw(model, rows):
    first_maps = repair.segment(model, [(r["p"], r["rgb"]) for r in rows])
    outputs = []
    rerun = []
    for r, field in zip(rows, first_maps, strict=True):
        p = r["p"]
        q = wider(p, r["frame"], field, r["g"])
        outputs.append([q, q])
        if q.area > p.area + 1:
            rerun.append(len(outputs) - 1)
    if rerun:
        second_maps = repair.segment(model, [(outputs[i][0], rows[i]["rgb"]) for i in rerun])
        for i, field in zip(rerun, second_maps, strict=True):
            r = rows[i]
            p = r["p"]
            a = outputs[i][0]
            q = wider(p, r["frame"], field, r["g"])
            if q.area <= a.area or q.area - a.area > 2 * (a.area - p.area):
                continue
            if (a - q).area > 0.2 * (a.area - p.area):
                continue
            outputs[i][1] = q
    for r, (a, b) in zip(rows, outputs, strict=True):
        yield dict(
            code=r["code"],
            photo=r["photo"],
            kind=r["kind"],
            g=r["g"],
            contact=bool(contacts(r["p"], r["frame"])),
            frame=first.dump(r["frame"]),
            shapes={
                name: first.dump(q) for name, q in dict(before=r["p"], once=a, twice=b).items()
            },
        )


def records():
    data = old.source("holdout")
    for j, i in enumerate(read(PLAN)["indices"]):
        x = first.clean(data[i])
        r, y = first.route.decode(x, j + 310000, "clip")
        lo = np.array(y.bounds[:2])
        hi = np.array(y.bounds[2:])
        left = np.array(r["p"].bounds[:2])
        right = np.array(r["p"].bounds[2:])
        side = int(np.argmax(np.r_[left - lo, hi - right]))
        for name, p in [("crop", r["p"]), ("touch", y)]:
            bounds = np.array(p.bounds)
            edges = bounds + np.array([-600, -600, 600, 600])
            edges[side] = bounds[side]
            yield dict(r, p=p, kind=name, frame=box(*edges))


def predict(model, source):
    out = []
    batch = []
    for i, r in enumerate(source):
        batch.append(r)
        if len(batch) == 24:
            out.extend(draw(model, batch))
            batch = []
        if i % 480 == 0:
            print(i)
    if batch:
        out.extend(draw(model, batch))
    return out


def peers(local, preds):
    # Only a second partial observation of the same roof may contribute to a context draft.
    for r, out in zip(local, preds, strict=True):
        p = r["p"]
        q = first.poly(out["shapes"]["twice"])
        if out["contact"]:
            for c in local:
                if c is r or not contacts(c["p"], c["frame"]):
                    continue
                d = np.array(c["origin"]) - r["origin"]
                if abs(d).max() > max(r["rgb"].shape + c["rgb"].shape):
                    continue
                t = translate(c["p"], *d)
                if p.intersection(t).area < max(
                    0.60 * min(p.area, t.area), 0.2 * max(p.area, t.area)
                ):
                    continue
                if not repair.same_grid(r, c):
                    continue
                union = p.union(t)
                if union.geom_type == "Polygon" and union.is_valid and not union.interiors:
                    q = union
                    out["peer"] = c["code"]
                    break
        out["shapes"]["context"] = first.dump(q)


def signature():
    from . import review_whole_eaves as judge

    return {
        str(f): digest(f)
        for f in [PRED, PLAN, first.LOCK, OUT / "fit.json", Path(__file__), Path(judge.__file__)]
    }


def main():
    reserve()
    if first.signature() != read(first.LOCK)["files"]:
        raise ValueError("Parent changed")
    first.route.check("route.json")
    model = first.route.load()
    local = list(first.local_inputs())
    pred = predict(model, local)
    peers(local, pred)
    tests = predict(model, records())
    if len(tests) != 1920 or len(pred) != 190:
        raise ValueError("Lost predictions")
    save(PRED, dict(local=pred, stress=tests))
    save(LOCK, dict(files=signature()))
    print(digest(LOCK))


if __name__ == "__main__":
    main()
