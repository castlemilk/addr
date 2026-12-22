"""Learn valley roles and the two physical junctions on photographs outside the evaluation areas."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import colour_edge_junctions as model
from .. import wing_crease_fit as optical
from .. import wing_valley_spans as wings
from ..intersecting_pitch_evidence import units
from ..roof_terrace_evidence import RoofImage
from . import mooroolbark_vicmap_corpus as vicmap
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_aerial_valley_roles import short_survey_lines
from .train_intersecting_pitches import splits
from .train_vicmap_long_folds import enrollment, local_marks
from .train_wing_junction_choice import variants
from .train_wing_valley_spans import survey_lines

WORK = Path(".run/colour-edge-junctions")
OUT = Path("docs/mooroolbark-residential/colour-edge-junctions")


def targets(p, ref):
    """Grade the outlet and head independently while requiring them to belong to one valley."""
    if not len(ref):
        return np.zeros((len(p), 6), dtype="f4")
    direction = units(p[:, 1] - p[:, 0])
    axis = units(ref[:, 1] - ref[:, 0])
    cosine = direction @ axis.T
    goal = np.where((cosine >= 0)[:, :, None, None], ref, ref[:, ::-1])
    delta = p[:, None] - goal
    dist = np.linalg.norm(delta, axis=3)
    angles = np.degrees(np.arccos(abs(cosine).clip(0, 1)))
    off = abs((delta * (axis[:, ::-1] * [-1, 1])[None, :, None]).sum(3))
    along = ((p[:, None] - ref[None, :, :1]) * axis[None, :, None]).sum(3)
    size = np.linalg.norm(ref[:, 1] - ref[:, 0], axis=1)
    overlap = (np.minimum(along.max(2), size) - np.maximum(0, along.min(2))).clip(0)
    share = overlap / np.minimum(np.linalg.norm(p[:, 1] - p[:, 0], axis=1)[:, None], size).clip(
        0.05
    )
    support = (
        share.clip(0, 1)
        * np.exp(-0.5 * ((angles / 12) ** 2 + (off.mean(2) / 0.47) ** 2))
        * (overlap / size).clip(0, 1) ** 0.4
    )
    match = reference_pairs(p, ref)
    affinity = support * np.exp(-dist.max(2) / 5)
    best = (match.astype(float) + affinity).argmax(1)
    ix = np.arange(len(p))
    geom = np.exp(-0.5 * ((angles[ix, best] / 14) ** 2 + (off[ix, best].mean(1) / 0.70) ** 2))
    ends = np.exp(-0.5 * (dist[ix, best] / 0.50) ** 2) * geom[:, None]
    return np.column_stack(
        [geom * share[ix, best].clip(0, 1), match[ix, best], ends, ends.min(1), support[ix, best]]
    ).astype("f4")


def build(uid, region, roof, g, views, ref, others, partial=False):
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "little"))
    ctx = model.Evidence(roof, g, views)
    scene = wings.scene_geometry(roof, g, views)
    raw = wings.candidates(scene)
    vertices = np.concatenate(scene[2]).reshape(-1, 2)
    candidates = np.concatenate([raw, ctx.corner_spans(vertices)])
    truth = np.asarray(ref, float).reshape(-1, 2, 2)
    other = np.asarray(others, float).reshape(-1, 2, 2)
    paths = [truth, other, variants(truth, rng, 32), variants(other, rng, 4)]
    if len(candidates):
        y = targets(candidates, truth)
        for mask, limit in ((y[:, 0] > 0.55, 105), (y[:, 0] <= 0.55, 64 if len(truth) else 26)):
            ix = np.flatnonzero(mask)
            paths.append(candidates[rng.choice(ix, min(len(ix), limit), replace=False)])
    # Fit native colour edges on both near-misses and incorrect roles. The optical maximum
    # is a competing proposal, including on roof steps and on roofs without a valley.
    for group in (truth, other):
        for seed in group[rng.permutation(len(group))[: (3 if group is truth else 1)]]:
            seed = variants(seed[None], rng, 1)[0]
            opts, _ = optical.alternatives(seed, ctx.readers, ctx.shape)
            if len(opts):
                paths.append(opts[rng.choice(len(opts), min(len(opts), 22), replace=False)])
    paths = np.concatenate(paths)
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    paths = paths[(length > 0.70) & (length < 26)]
    paths = paths[wings.unique(paths, 0.075)]
    if partial:
        paths = paths[(targets(paths, truth)[:, 0] > 0.4) | reference_pairs(paths, other).any(1)]
    if not len(paths):
        return None
    q, _, _ = ctx.orient(paths)
    y = targets(q, truth)
    x = ctx.describe(paths)
    dest = WORK / "fit" / (uid + ".npz")
    np.savez_compressed(dest, x=x, y=y)
    return dict(
        id=uid,
        region=region,
        partial=partial,
        valleys=len(truth),
        examples=len(y),
        matches=int(y[:, 1].sum()),
        weightsSource=digest(dest),
    )


def collect(job):
    tag, row = job
    cv2.setNumThreads(1)
    if tag == "survey":
        roof, g, _, _, views = photographed(row)
        short, cat = short_survey_lines(row)
        valleys = np.concatenate([survey_lines(row, "valley"), short[cat == 0]])
        other = np.concatenate(
            [survey_lines(row, k) for k in ("terrace-step", "ridge", "hip")] + [short[cat == 1]]
        )
        return build(row["id"], row["spatialGroup"], roof, g, views, valleys, other)
    path = vicmap.WORK / "chips" / (row["id"] + ".png")
    if digest(path) != row["chipSha256"]:
        raise ValueError("Vicmap original changed")
    roof, g = Polygon(row["rings"][0], row["rings"][1:]), row["g"]
    with Image.open(path) as im:
        views = [RoofImage(im.convert("RGB"), roof, g)]
    labels = local_marks(tag, row)
    val = np.array([q["points"] for q in labels if q["kind"] == "valley"]) * g
    other = np.array([q["points"] for q in labels if q["kind"] != "valley"]) * g
    return build(row["id"], "vicmap-" + tag, roof, g, views, val, other, True)


def prepare():
    roster = splits()
    native = enrollment()
    jobs = [("survey", r) for r in roster["train"]] + list(native["fit"]) + list(native["earlier"])
    excluded = {
        r["id"] for part in ("calibration", "test", "human-evaluation") for r in roster[part]
    }
    if any(r["id"] in excluded for _, r in jobs):
        raise ValueError("A fitting roof also occurs in evaluation")
    (WORK / "fit").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        items = []
        for i, r in enumerate(pool.map(collect, jobs, chunksize=2), 1):
            if r:
                items.append(r)
            if i % 300 == 0:
                print("Fitting photographs", i, flush=True)
    write(WORK / "roster.json", items)
    print("Training roofs", len(items), flush=True)


def fit():
    from sklearn.ensemble import ExtraTreesRegressor

    roster = read(WORK / "roster.json")
    xs, ys, weights = [], [], []
    for r in roster:
        file = WORK / "fit" / (r["id"] + ".npz")
        if digest(file) != r["weightsSource"]:
            raise ValueError("Fitting samples changed")
        with np.load(file) as f:
            x, y = f["x"], f["y"]
        xs.append(x)
        ys.append(y)
        weights.append(
            (2.0 if r["partial"] else 1.0)
            * np.where(y[:, 1] > 0, 1.8, 1)
            / max(1, (len(x) / 75) ** 0.42)
        )
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    forest = ExtraTreesRegressor(
        n_estimators=88,
        max_depth=16,
        min_samples_leaf=7,
        max_features=0.82,
        n_jobs=7,
        random_state=93268,
    )
    forest.fit(x, y, sample_weight=w)
    pack = arrays(forest)
    np.testing.assert_allclose(model.estimates(x[:140], pack), forest.predict(x[:140]), atol=2e-6)
    np.savez_compressed(model.MODEL.with_suffix(".npz"), **pack)
    write(
        WORK / "fit.json",
        dict(
            version=model.VERSION,
            weights=digest(model.MODEL.with_suffix(".npz")),
            roster=digest(WORK / "roster.json"),
            roofs=len(roster),
            examples=len(y),
            features=x.shape[1],
            markedValleys=sum(r["valleys"] for r in roster),
            matches=int(y[:, 1].sum()),
            localRoofs=sum(r["partial"] for r in roster),
        ),
    )
    print(read(WORK / "fit.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "fit", "both"], default="both", nargs="?")
    stage = parser.parse_args().stage
    if stage in ("prepare", "both"):
        prepare()
    if stage in ("fit", "both"):
        fit()
