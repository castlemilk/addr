"""Train on neighbouring directions and wrong junctions on independent, registered roofs."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import wing_junction_choice as choice
from .. import wing_valley_spans as old
from ..roof_terrace_evidence import RoofImage
from . import mooroolbark_vicmap_corpus as vicmap
from .roof_face_labels import swiss_lines
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_aerial_valley_roles import short_survey_lines
from .train_intersecting_pitches import splits
from .train_valley_junctions import PRIMARY, registered_roofs, training_tiles
from .train_vicmap_long_folds import enrollment, local_marks
from .train_wing_valley_spans import survey_lines

WORK = Path(".run/wing-junction-choice")
DEV_TILE = "2600-1198"


def labels(paths, refs, groups=False):
    """A slightly rotated true valley is correctable. An adjacent hip is a hard negative."""
    y = np.zeros((len(paths), 7), dtype="f4")
    if not len(refs):
        return (y, np.full(len(y), -1, dtype=np.int16)) if groups else y
    u, n, length, _ = choice.axes(paths)
    v = choice.axes(refs)[0]
    dot = u @ v.T
    best = np.where((dot >= 0)[:, :, None, None], refs[None], refs[None, :, ::-1])
    delta = best - paths[:, None]
    tang = abs((delta * u[:, None, None]).sum(3))
    off = abs((delta * n[:, None, None]).sum(3))
    angle = np.degrees(np.arccos(np.clip(abs(dot), 0, 1)))
    gap = np.linalg.norm(delta, axis=3).max(2)
    cost = (
        off.mean(2) / 0.40
        + off.max(2) / 0.95
        + tang.mean(2) / (0.4 + 0.14 * length[:, None])
        + angle / 28
    )
    index = cost.argmin(1)
    slot = np.arange(len(paths))
    target = best[slot, index]
    valid = (
        (off[slot, index].max(1) < 0.90)
        & (tang[slot, index].max(1) < np.minimum(2.1, 0.55 + 0.30 * length))
        & (angle[slot, index] < 22)
    )
    match = reference_pairs(paths, refs)[slot, index]
    y[:, 0] = valid | match
    y[:, 1] = (
        np.exp(-0.5 * ((gap[slot, index] / 0.49) ** 2 + (angle[slot, index] / 6.0) ** 2)) * y[:, 0]
    )
    y[:, 2:6] = choice.offsets(paths, target).reshape(-1, 4).clip(-0.65, 0.65)
    y[:, 6] = match
    return (y, np.where(y[:, 0] > 0, index, -1).astype(np.int16)) if groups else y


def variants(refs, rng, n):
    if not len(refs):
        return old.EMPTY
    p = np.repeat(refs, n, axis=0)
    u, norm, length, _ = choice.axes(p)
    strength = rng.choice([0.08, 0.22, 0.45, 0.78, 1.15], len(p))
    side = rng.normal(size=(len(p), 2)) * strength[:, None]
    along = (
        rng.normal(size=(len(p), 2))
        * strength[:, None]
        * np.minimum(2.4, 0.4 + length[:, None] / 4)
    )
    return p + norm[:, None] * side[:, :, None] + u[:, None] * along[:, :, None]


def make_item(uid, tile, part, views, g, roof, ref, other, partial=False):
    dest = WORK / "strips" / part / (uid + ".npz")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "little"))
    ref = np.asarray(ref, dtype=float).reshape(-1, 2, 2)
    other = np.asarray(other, dtype=float).reshape(-1, 2, 2)
    other = other[rng.choice(len(other), min(24, len(other)), replace=False)]
    examples = [
        ref,
        other,
        variants(ref, rng, 35),
        variants(other, rng, 3 if len(ref) or partial else 1),
    ]
    if not partial:
        scene = old.scene_geometry(roof, g, views[:1])
        candidates = old.candidates(scene)
        if len(candidates):
            near = labels(candidates, ref)[:, 0] > 0
            for mask, limit in ((near, 70), (~near, 36 if len(ref) else 12)):
                idx = np.flatnonzero(mask)
                examples.append(candidates[rng.choice(idx, min(limit, len(idx)), replace=False)])
    p = np.concatenate(examples)
    length = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    p = p[(length >= 0.72) & (length < 26)]
    if not len(p):
        return None
    p = p[old.unique(p, 0.06)]
    y, group = labels(p, ref, groups=True)
    if partial and len(other):
        # Only explicitly annotated non-valleys supply native negative evidence.
        observed = (y[:, 0] > 0) | reference_pairs(p, other).any(1)
        p, y, group = p[observed], y[observed], group[observed]
    if not len(p):
        return None
    x = np.concatenate([choice.strips(v, p) for v in views])
    y = np.tile(y, (len(views), 1))
    np.savez_compressed(dest, x=x, y=y, group=np.tile(group, len(views)))
    return dict(
        id=uid,
        tile=tile,
        part=part,
        examples=len(x),
        valleys=len(ref),
        views=len(views),
        near=int(y[:, 0].sum()),
        matched=int(y[:, 6].sum()),
        sha256=digest(dest),
    )


def catalogue(row):
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    short, classes = short_survey_lines(row)
    truth = np.concatenate([survey_lines(row, "valley"), short[classes == 0]])
    kinds = [survey_lines(row, k) for k in ("hip", "ridge", "terrace-step")]
    return make_item(
        row["id"],
        row["spatialGroup"],
        "fit",
        views,
        g,
        roof,
        truth,
        np.concatenate([*kinds, short[classes == 1]]),
    )


def bern(job):
    tile, spec = job
    cv2.setNumThreads(1)
    part = "validation" if tile == DEV_TILE else "fit"
    if (
        digest(PRIMARY / (tile + ".roofs.json"))
        != read(PRIMARY / "survey-partitions.json")["partitions"][tile]
    ):
        raise ValueError("Archived survey changed")
    records = []
    for uid, photo, roof, g, shift, tri in registered_roofs(PRIMARY, tile, spec, fine=True):
        marks = swiss_lines(tri, g, shift)
        if (
            not marks["valley"]
            and int.from_bytes(hashlib.sha256(uid.encode()).digest()[:2], "big") % 3
        ):
            continue
        other = [*marks["hip"], *marks["ridge"]]
        r = make_item(
            uid,
            tile,
            part,
            [RoofImage(photo, roof, g)],
            g,
            roof,
            np.array(marks["valley"]) * g,
            np.array(other) * g,
        )
        if r:
            records.append(r)
    return records


def native(job):
    role, r = job
    chip = vicmap.WORK / "chips" / (r["id"] + ".png")
    if digest(chip) != r["chipSha256"]:
        raise ValueError("Native source changed")
    roof = Polygon(r["rings"][0], r["rings"][1:])
    g = r["g"]
    with Image.open(chip) as im:
        view = RoofImage(im.convert("RGB"), roof, g)
    marks = local_marks(role, r)
    ref = [q["points"] for q in marks if q["kind"] == "valley"]
    other = [q["points"] for q in marks if q["kind"] != "valley"]
    return make_item(
        r["id"],
        "vicmap-" + role,
        "validation" if role in ("tune", "check") else "fit",
        [view],
        g,
        roof,
        np.array(ref) * g,
        np.array(other) * g,
        partial=True,
    )


def collect():
    groups = splits()
    owners = {r["id"] for k in ("calibration", "test", "human-evaluation") for r in groups[k]}
    regions = {r["spatialGroup"] for part in groups.values() for r in part}
    archive = [(k, v) for k, v in training_tiles().items() if v["split"] == "train"]
    if any(k in regions for k, _ in archive):
        raise ValueError("Training and evaluation share photography")
    for part in ("fit", "validation"):
        (WORK / "strips" / part).mkdir(parents=True, exist_ok=True)
    roles = enrollment()
    with ProcessPoolExecutor(7) as pool:
        futures = [pool.submit(bern, arg) for arg in archive]
        records = [v for v in pool.map(catalogue, groups["train"], chunksize=5) if v]
        nrows = [m for role in ("fit", "earlier", "tune", "check") for m in roles[role]]
        records.extend(v for v in pool.map(native, nrows, chunksize=2) if v)
        for job in futures:
            records.extend(job.result())
    ids = {r["id"] for r in records}
    if len(ids) != len(records) or ids & owners:
        raise ValueError("Repeated roof or overlap with a reserved drawing")
    write(WORK / "training-roofs.json", records)
    print(
        {
            part: {
                k: sum(r[k] for r in records if r["part"] == part)
                for k in ("examples", "valleys", "near")
            }
            for part in ("fit", "validation")
        },
        flush=True,
    )


if __name__ == "__main__":
    collect()
