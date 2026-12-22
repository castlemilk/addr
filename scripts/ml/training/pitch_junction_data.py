"""Prepare segment votes on development roofs, with surveyed small-to-large pitch joins."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import union_all
from shapely.geometry import Polygon

from ..roof_line_field import SIZE
from . import roof_line_field_data as parent
from .heldout_valley_roofs import surveyed_valleys
from .prepare_roof_crests import surveyed_crests
from .small_eave_returns import digest, read, write

OUT = Path("docs/mooroolbark-residential/pitch-junctions-v2")
WORK = Path(".run/pitch-junctions-v2")
ROLES = ("valley", "ridge")


def wing_valleys(tri, valleys):
    """Trace the two visible planes at a surveyed valley and measure their connected plan areas."""
    n = len(tri)
    label = list(range(n))

    def group(i):
        while label[i] != i:
            label[i] = label[label[i]]
            i = label[i]
        return i

    uv = tri[:, 1:, :2] - tri[:, :1, :2]
    det = np.linalg.det(uv)
    ok = np.abs(det) > 0.06
    inv = np.zeros_like(uv)
    inv[ok] = np.linalg.inv(uv[ok])
    grad = np.einsum("nij,nj->ni", inv, tri[:, 1:, 2] - tri[:, :1, 2])
    sides = {}
    for i, t in enumerate(tri):
        if not ok[i]:
            continue
        for a, b in zip(t, np.roll(t, -1, axis=0), strict=True):
            edge = tuple(sorted((tuple(a.round(2)), tuple(b.round(2)))))
            for j in sides.get(edge, ()):
                if np.linalg.norm(grad[i] - grad[j]) < 0.047:
                    label[group(j)] = group(i)
            sides.setdefault(edge, []).append(i)
    labels = np.array([group(i) for i in range(n)])
    areas = np.bincount(labels, weights=abs(det) * 0.5, minlength=n)

    def face(q):
        delta = q - tri[:, 0, :2]
        loc = np.einsum("ni,nij->nj", delta, inv)
        inside = ok & (loc.min(1) >= -1e-6) & (loc.sum(1) <= 1.000001)
        if not inside.any():
            return None
        z = tri[:, 0, 2] + (grad * delta).sum(1)
        return int(np.where(inside, z, -np.inf).argmax())

    result = []
    for a, b in np.asarray(valleys).reshape(-1, 2, 2):
        delta = b - a
        across = delta[::-1] * [-1, 1] / np.linalg.norm(delta)
        votes = 0
        for station in (0.25, 0.50, 0.75):
            c = a + station * delta
            left, right = face(c - across * 0.32), face(c + across * 0.32)
            if left is None or right is None or labels[left] == labels[right]:
                continue
            small, big = sorted([areas[labels[left]], areas[labels[right]]])
            if (
                small >= 2.5
                and small <= 0.60 * big
                and min(np.linalg.norm(grad[left]), np.linalg.norm(grad[right])) > 0.10
            ):
                votes += 1
        result.append(votes >= 2)
    return result


def targets(refs):
    """At each crease pixel supervise a vote to the segment centre, axis and both ends."""
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float32)
    out = np.zeros((len(ROLES), 6, SIZE, SIZE), np.float32)
    for planes, lines in zip(out, refs, strict=True):
        for a, b in np.asarray(lines).reshape(-1, 2, 2):
            d = b - a
            length = np.linalg.norm(d)
            if length < 1e-6:
                continue
            u = d / length
            mid = (a + b) / 2
            along = np.clip((xx - a[0]) * u[0] + (yy - a[1]) * u[1], 0, length)
            distance2 = (xx - a[0] - along * u[0]) ** 2 + (yy - a[1] - along * u[1]) ** 2
            heat = np.exp(-distance2 / (2 * 1.65**2))
            near = (heat > planes[0]) & (heat > 0.014)
            planes[0] = np.maximum(planes[0], heat)
            center = np.exp(-((xx - mid[0]) ** 2 + (yy - mid[1]) ** 2) / (2 * 2.1**2))
            planes[1] = np.maximum(planes[1], center)
            planes[2, near] = (mid[0] - xx[near]) / 32
            planes[3, near] = (mid[1] - yy[near]) / 32
            planes[4, near] = (u[0] ** 2 - u[1] ** 2) * length / 64
            planes[5, near] = 2 * u[0] * u[1] * length / 64
    out[:, :2] *= 127
    out[:, 2:] *= 64
    return np.int8(np.clip(np.rint(out), -127, 127))


def tile(job):
    name, spec = job
    old = read(parent.OUT / "training-sources.json")[name]
    ids = parent.WORK / (name + ".json")
    pile = parent.WORK / (name + ".npz")
    assert digest(ids) == old["ids"] and digest(pile) == old["array"]
    rows = read(ids)
    folder = Path(spec["folder"])
    file = folder / (name + ".roofs.json")
    receipt = read(folder / "survey-partitions.json")
    assert (
        digest(file) == receipt["partitions"][name]
        and receipt["source"] == spec["survey"]["sha256"]
    )
    roofs = dict(read(file))
    y = []
    annotations = []
    with np.load(pile) as src:
        maps = src["y"][:, :3]
    for ix, r in enumerate(rows):
        tri = np.asarray(roofs[r["id"]], dtype=float)
        eave = union_all([Polygon(t[:, :2]) for t in tri]).simplify(0.85, preserve_topology=True)
        center = np.asarray(eave.bounds).reshape(2, 2).mean(0) * [1, -1] + [0, 1000]
        origin = center - (SIZE - 1) * r["g"] / 2
        v = surveyed_valleys(tri)
        ridges = surveyed_crests(tri)["ridge"]
        wing = wing_valleys(tri, v) if len(v) else []
        xy = [
            (np.asarray(lines).reshape(-1, 2, 2) * [1, -1] + [0, 1000] - origin) / r["g"]
            for lines in (v, ridges)
        ]
        # Cross-check survey registration against the independently frozen raster labels.
        for channel, lines in zip((2, 0), xy, strict=True):
            if len(lines):
                mid = np.rint(lines.mean(1)).astype(int).clip(0, SIZE - 1)
                if np.median(maps[ix, channel, mid[:, 1], mid[:, 0]]) < 110:
                    raise ValueError("Segment frame does not match the pinned chip: " + r["id"])
        y.append(targets(xy))
        annotations.append(
            dict(
                id=r["id"],
                smallJoins=sum(wing),
                valleys=len(v),
                ridges=len(ridges),
                spans=[q.round(5).tolist() for q in xy],
            )
        )
    file = WORK / (name + "-votes.npy")
    np.save(file, np.array(y))
    refs = WORK / (name + "-spans.json")
    write(refs, annotations)
    print(name, len(rows), sum(bool(r["smallJoins"]) for r in annotations), flush=True)
    return name, dict(
        targets=digest(file), spans=digest(refs), parent=old["array"], roofs=len(rows)
    )


def prepare():
    dev = {t: s for t, s in read(parent.SOURCES).items() if s["split"] in ("fit", "rankfit")}
    with ProcessPoolExecutor(4) as pool:
        result = dict(pool.map(tile, dev.items()))
    write(OUT / "development.json", result)


if __name__ == "__main__":
    prepare()
