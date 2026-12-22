"""Train an outer footprint membership check on disjoint aerials.

For a cut we withhold a full end from the input polygon only. A separate task
starts on the highest level of buildings with a surveyed connected lower part.
No level heights, crop location, roof size, titles or IDs enter the classifier.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import roof_attached_sections as detector
from ..roof_level_support import mag, segments
from ..roof_missing_wings import unit
from .train_eave_continuity import OUT as PREVIOUS
from .train_eave_continuity import digest, roster, split_check, survey, write

OUT = PREVIOUS / "sections"
WORK = Path(".run/roof-redraw/attached-sections")
SOURCE = Path(detector.__file__)
GROUPS = ("train", "calibration", "survey", "repeat", "confirmation", "unseen")


def hide_end(p, g, rng, *, test):
    """Cut across a major axis. Some bases end in a narrower shoulder."""
    z = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        z = z[::-1]
    for i in rng.permutation(len(z)):
        a, b = z[i], z[(i + 1) % len(z)]
        length = mag(b - a) * g
        if not 4 <= length <= 32:
            continue
        u = unit(b - a)
        basis = np.stack([u, u[::-1] * [-1, 1]])
        xy = (z - a) @ basis.T * g
        breadth = xy[:, 1].max()
        if breadth < 6 or xy[:, 1].min() < -0.28:
            continue
        depth = min(17, breadth * (rng.uniform(0.31, 0.47) if test else rng.uniform(0.22, 0.50)))
        if depth < 2.8:
            continue
        left, right = xy[:, 0].min() - 1, xy[:, 0].max() + 1
        cut = [[left, -1], [right, -1], [right, depth], [left, depth]]
        if rng.random() < 0.50:
            dx = length * rng.uniform(0.12, 0.36)
            dy = min((breadth - depth) / 2, rng.uniform(1, 4))
            cut = [
                [left, -1],
                [right, -1],
                [right, depth + dy],
                [length - dx, depth + dy],
                [length - dx, depth],
                [left, depth],
            ]
        rest = p.difference(Polygon(a + np.asarray(cut) @ basis / g))
        if (
            rest.geom_type != "Polygon"
            or rest.interiors
            or rest.is_empty
            or not 0.49 < rest.area / p.area < 0.92
            or (p.area - rest.area) * g * g < 18
        ):
            continue
        yield rest
        return


def scenes(p, low, g, seed, test):
    # A real, contiguous lower surface contributes to the projected footprint.
    # Do not label a separate building on the basis of proximity.
    reference = p
    if low is not None and not low.is_empty:
        combined = p.union(low)
        if (
            combined.geom_type != "Polygon"
            or combined.interiors
            or not combined.is_valid
            or combined.boundary.is_empty
        ):
            return
        reference = combined
    if not reference.is_valid or reference.is_empty:
        return
    yield "intact", reference, reference
    if (reference.area - p.area) * g * g >= 18:
        yield "level", p, reference
    rng = np.random.default_rng(seed + (32901 if test else 33847))
    for partial in hide_end(reference, g, rng, test=test):
        yield "masked", partial, reference


def examples(job):
    group, row = job
    cv2.setNumThreads(1)
    case = survey(row)
    if not case or row["reference"]["policy"] not in ("intact", "separate"):
        return
    p, low, rgb, g, seed = case
    lines = segments(rgb, g)
    items, xs, labels = [], [], []
    for kind, current, truth in scenes(p, low, g, seed, group not in GROUPS[:2]):
        choices, x = detector.observe(current, rgb, g, lines)
        if choices:
            xs.append(x)
        items.append(
            dict(
                kind=kind,
                count=len(choices),
                g=g,
                start=current.wkt,
                reference=truth.wkt,
                candidates=[c.ring.tolist() for c in choices],
                support=[c.support for c in choices],
            )
        )
        for c in choices:
            part = Polygon(c.ring)
            labels.append(part.intersection(truth).area / part.area)
    return row["input"]["id"], items, xs, labels


def prepare(groups):
    WORK.mkdir(parents=True, exist_ok=True)
    splits = split_check()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for group in groups:
            items, xs, y = [], [], []
            jobs = ((group, row) for _, row in roster(group))
            for batch in pool.map(examples, jobs, chunksize=20):
                if not batch:
                    continue
                uid, scenes_by_id, x, fractions = batch
                items.extend(dict(uid=uid, **r) for r in scenes_by_id)
                xs.extend(x)
                y.extend(fractions)
            path = WORK / (group + ".npz")
            np.savez_compressed(path, x=np.vstack(xs), y=y)
            stats = Counter(s["kind"] for s in items)
            seen = Counter(s["kind"] for s in items if s["count"])
            print(group, stats, seen, len(y), sum(v < 0.65 for v in y))
            write(
                WORK / (group + ".json"),
                dict(
                    ids=splits[group],
                    source=digest(SOURCE),
                    code=digest(Path(__file__)),
                    data=digest(path),
                    items=items,
                ),
            )


def load_group(key, splits):
    from .predict_shadow_eaves import read

    info = read(WORK / (key + ".json"))
    path = WORK / (key + ".npz")
    if (
        info["ids"] != splits[key]
        or info["data"] != digest(path)
        or info["source"] != digest(SOURCE)
        or info["code"] != digest(Path(__file__))
    ):
        raise ValueError("Stale section examples")
    with np.load(path) as batch:
        x, y = batch["x"], batch["y"]
    if (
        len(x) != len(y)
        or len(x) != sum(s["count"] for s in info["items"])
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid section features")
    return info["items"], x, y


if __name__ == "__main__":
    prepare(GROUPS)
