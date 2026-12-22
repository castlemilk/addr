"""Learn to rank competing photographed wing ends with out-of-region drawing calibration."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import aerial_valley_roles as previous
from .. import wing_valley_spans as model
from ..roof_line_field import _session
from . import calibrate_aerial_valley_roles as baseline
from . import calibrate_wing_valley_spans as policy
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import splits
from .train_wing_valley_spans import WORK, endpoint_gaps

BANK = WORK / "fusion-inputs"


@cache
def session():
    return _session(WORK / "wing-field.onnx", read(WORK / "field-training.json")["weights"])


def collect(job):
    raw, row = job
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    card, _ = previous.registered()
    graph = previous.apply(raw["graph"], baseline.unpack(raw), g, card["policy"], card["weights"])
    inputs = model.observe(graph, roof, g, views, policy.weights(), session())
    if inputs is None:
        p, ids, x = model.EMPTY, [], np.empty((0, 36), "f4")
        outline = roof
    else:
        outline, p, ids, x = inputs
    old = {q["id"]: np.array(q["points"]) * g for q in graph["lines"] if q["kind"] == "valley"}
    paths = np.concatenate([p, np.array([old[i] for i in ids]).reshape(-1, 2, 2)])
    refs = np.asarray(raw["valley"] + raw["shortValley"]).reshape(-1, 2, 2)
    both = endpoint_gaps(paths, refs)
    match = reference_pairs(paths, refs)
    close = (
        np.where(match, np.exp(-0.5 * (both / 0.5) ** 2), 0).max(1)
        if len(refs)
        else np.zeros(len(paths))
    )
    y = np.column_stack([match.any(1), close])
    np.savez_compressed(BANK / (row["id"] + ".npz"), x=x, y=y, p=p, ids=np.array(ids, dtype=str))
    return dict(
        id=row["id"],
        g=g,
        views=len(views),
        graph=graph,
        ring=list(outline.exterior.coords),
        holes=[list(h.coords) for h in outline.interiors],
        region=row["spatialGroup"],
        valley=raw["valley"],
        shortValley=raw["shortValley"],
        step=raw["step"],
        numPairs=len(p),
        close=(both[: len(p), : len(raw["valley"])] <= 0.5).any(0).tolist(),
    )


def region(tile):
    # These two adjoining squares belong to the same town.
    return "2665-66-1258" if tile in ("2665-1258", "2666-1258") else tile


def build():
    groups = splits()
    rows = {r["id"]: r for r in groups["calibration"]}
    src = baseline.WORK / "calibration.jsonl.gz"
    if digest(src) != read(baseline.WORK / "calibration-seal.json")["predictions"]:
        raise ValueError("Straight-connector calibration drawings changed")
    BANK.mkdir(exist_ok=True)
    with gzip.open(src, "rt") as f:
        work = [
            (
                r,
                {
                    k: rows[r["id"]][k]
                    for k in (
                        "id",
                        "eave",
                        "image",
                        "registeredPhoto",
                        "metresPerPixel",
                        "spatialGroup",
                    )
                },
            )
            for r in map(json.loads, f)
        ]
    with ProcessPoolExecutor(6) as pool, gzip.open(WORK / "fusion-roofs.jsonl.gz", "wt") as out:
        for i, r in enumerate(pool.map(collect, work, chunksize=2), 1):
            out.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 100 == 0:
                print("Whole-roof calibration", i, flush=True)


def fit():
    from sklearn.ensemble import ExtraTreesRegressor

    from .fit_roof_shapes import arrays

    with gzip.open(WORK / "fusion-roofs.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    x, y, weight, group = [], [], [], []
    for r in rows:
        with np.load(BANK / (r["id"] + ".npz"), allow_pickle=False) as a:
            xx, yy, n = a["x"], a["y"], len(a["p"])
        if not len(xx):
            continue
        rng = np.random.default_rng(sum(r["id"].encode()))
        positive = yy[:, 0] > 0

        def sample(ix, cap, rng=rng):
            return rng.choice(ix, min(len(ix), cap), replace=False)

        off = np.flatnonzero(~positive)
        # Include strong isolated shadows and hip lookalikes, as well as ordinary unmarked spans.
        hard = off[np.argsort(-(xx[off, 9] + xx[off, 0] + xx[off, 10]), kind="stable")[:160]]
        ii = np.unique(
            np.r_[
                sample(np.flatnonzero(positive), 90),
                sample(off, 90),
                sample(hard, 85),
                np.arange(n, len(xx)),
            ]
        )
        x.append(xx[ii])
        y.append(yy[ii])
        group.extend([region(r["region"])] * len(ii))
        weight.append(np.where(positive[ii], 3.0, 1.0) / np.sqrt(len(ii)))
    x, y, group, weight = (
        np.concatenate(x),
        np.concatenate(y),
        np.array(group),
        np.concatenate(weight),
    )
    forests = {}
    for held in sorted(set(group)) + ["release"]:
        keep = group != held
        forest = ExtraTreesRegressor(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=12,
            max_features=0.76,
            n_jobs=6,
            random_state=38111,
        )
        forest.fit(x[keep], y[keep], sample_weight=weight[keep])
        # A second view of each candidate uses only image evidence and basic geometry.
        # Combining both forests avoids making a correct crest in the parent a prerequisite.
        visual = ExtraTreesRegressor(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=12,
            max_features=0.76,
            n_jobs=6,
            random_state=38111,
        )
        visual.fit(x[keep, :36], y[keep], sample_weight=weight[keep])
        prediction = (forest.predict(x[:120]) + visual.predict(x[:120, :36])) / 2
        forest.estimators_.extend(visual.estimators_)
        pack = arrays(forest)
        np.testing.assert_allclose(model.estimates(x[:120], pack), prediction, atol=1e-7)
        forests[held] = pack
        print("Fusion", held, int(keep.sum()), flush=True)
    np.savez_compressed(WORK / "fusion.npz", **forests["release"])
    path = WORK / "calibration.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for r in rows:
            with np.load(BANK / (r["id"] + ".npz"), allow_pickle=False) as a:
                x, p, ids = a["x"], a["p"].astype(float), a["ids"].tolist()
            r["entries"], r["prior"] = [], {}
            if len(p):
                roof = Polygon(r["ring"], r["holes"])
                _, _, r["entries"], r["prior"] = model.choose(
                    (roof, p, ids, x), r["g"], forests[region(r["region"])]
                )
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    groups = splits()
    counts = {
        str(part): sum(
            any(q["kind"] == "valley" for q in r["internalLines"]) == part
            for r in groups["calibration"]
        )
        for part in (False, True)
    }
    write(
        WORK / "calibration-seal.json",
        dict(
            drawings=digest(path),
            weights=digest(WORK / "trained.npz"),
            field=digest(WORK / "wing-field.onnx"),
            fusion=digest(WORK / "fusion.npz"),
            fusionRoofs=len(rows),
            fusionExamples=len(y),
            regions=sorted(set(group)),
            stratumRoofs=counts,
            parent=digest(baseline.WORK / "calibration.jsonl.gz"),
        ),
    )


if __name__ == "__main__":
    build()
    fit()
