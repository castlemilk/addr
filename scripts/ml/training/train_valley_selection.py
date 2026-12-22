"""Fit and calibrate the two valley decisions with geographically separate aerials."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import first_valley_junctions as first
from .. import parallel_roof_bays
from .. import roof_valley_selection as model
from ..adjacent_crest_valleys import offset
from ..roof_shape_model import estimates
from . import first_valley_sources as data
from .edit_crest_weights import write_atomic_npz
from .fit_roof_shapes import arrays
from .terrace_rim_learning import reference_pairs
from .train_first_valley import split_rosters
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/valley-selection")
OUT = Path("docs/mooroolbark-residential/valley-selection")
CANDIDATE = WORK / "candidate.json"


def examples(job):
    split, r = job
    uid, g = r["id"], r["metresPerPixel"]
    src = data.WORK / "bank" / split / (uid + ".npz")
    val = survey_lines(r, "valley")
    extra = not src.exists()
    if extra:
        # The parent withheld banks on already seeded calibration roofs. They still supply genuine
        # neighbouring-bay examples, including positives from the added, disjoint survey tiles.
        long = val[np.linalg.norm(val[:, 1] - val[:, 0], axis=1) >= 5]
        if not len(long):
            return None
        path = Path(r["image"]["path"])
        if digest(path) != r["image"]["sha256"]:
            raise ValueError("Development image changed")
        with Image.open(path) as im:
            roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
            pp, xx, through = first.observe(im, roof, g)
        bank = dict(p=pp, x=xx, through=through)
    else:
        with np.load(src, allow_pickle=False) as d:
            bank = {k: d[k] for k in ("p", "x", "through")}
            if "bay" in d:
                bank.update(bay=d["bay"], bf=d["bf"])
    p, x = model.junction_options(bank)
    hits = reference_pairs(p, val).any(1)
    if extra:
        x, hits = [], np.empty(0, dtype=bool)
    elif split == "calibration" and len(p):
        # Keep only the proposal that the deployed parent can actually nominate.
        card, *heads = first.registered()
        roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
        graph = read(data.WORK / "graphs/calibration" / (uid + ".json"))["graph"]
        roof = first.active(roof, graph)
        with np.load(data.WORK / "midspan/calibration" / (uid + ".npz")) as d:
            bank.update(mids=d["mids"], mx=d["mx"])
        result = first.drawing(graph, roof, g, bank, card, heads)["firstValleyJunction"]
        nom = result.get("nomination")
        keep = (
            [i for i, q in enumerate(p) if offset(q, np.array(nom["points"]) * g) < 0.12]
            if nom and nom["kind"] == "eave to junction"
            else []
        )
        x = np.asarray(x)[keep]
        hits = hits[keep]
    out = dict(junction=(x, hits), bay=([], []))
    if not len(val):
        return out
    # Only full-width parent valleys can ever seed another bay. Training uses surveyed examples
    # as anchors. Visually plausible crests in the same bank supply negative examples.
    wide = bank["p"][bank["through"].astype(bool)]
    if not len(wide):
        return out
    found = reference_pairs(wide, val)
    seeds = [q for j, q in enumerate(val) if found[:, j].any()]
    if not seeds:
        return out
    if "bay" not in bank:
        roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
        if digest(Path(r["image"]["path"])) != r["image"]["sha256"]:
            raise ValueError("Development aerial changed")
        with Image.open(r["image"]["path"]) as im:
            bank["bay"], bank["bf"] = parallel_roof_bays.observe(im, roof, g)
    bx, by = [], []
    for seed in seeds:
        options, xx = model.bay_options(seed, bank["bay"], bank["bf"], wide)
        if len(xx):
            # The seed itself cannot be a target.
            other = [v for v in val if offset(v, seed) > 1.0]
            bx.extend(xx)
            by.extend(reference_pairs(options, other).any(1))
    out["bay"] = (bx, by)
    return out


def fit():
    rosters = split_rosters()
    report = dict(version=model.VERSION, weights={}, threshold={}, splits={}, calibration={})
    banks = {}
    for split, rows in rosters.items():
        rows.extend(
            r for f in sorted((WORK / "development" / split).glob("*/rows.json")) for r in read(f)
        )
    from .first_valley_replay import evaluation

    held = [r for r, _ in evaluation()] + read(data.WORK / "confirmation/roster.json")
    sets = [
        [
            {r["id"].removeprefix("edit-") for r in rs},
            {r.get("spatialGroup", r.get("tile")) for r in rs},
            {r["image"]["sha256"] for r in rs},
        ]
        for rs in [rosters["train"], rosters["calibration"], held]
    ]
    for i, group in enumerate(sets):
        for earlier in sets[:i]:
            if any(a & b for a, b in zip(earlier, group, strict=True)):
                raise ValueError("Training, calibration and held-out roofs overlap")
    for split, rows in rosters.items():
        report["splits"][split] = dict(
            roofs=len(rows), tiles=sorted({r["spatialGroup"] for r in rows})
        )
        with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            values = list(pool.map(examples, ((split, r) for r in rows), chunksize=8))
        for kind in ("bay", "junction"):
            chunks = [v[kind] for v in values if v and len(v[kind][0])]
            x = np.concatenate([c[0] for c in chunks])
            y = np.concatenate([c[1] for c in chunks])
            groups = np.concatenate([np.full(len(c[1]), i) for i, c in enumerate(chunks)])
            banks[split, kind] = (x, y, groups)
            np.savez_compressed(WORK / f"{split}-{kind}.npz", x=x, y=y, groups=groups)
            report["splits"][split][kind] = dict(
                cases=len(y),
                hits=int(y.sum()),
                roofs=len(chunks),
                positiveRoofs=len(np.unique(groups[y.astype(bool)])),
            )
            print(split, kind, report["splits"][split][kind], flush=True)
    for kind in ("bay", "junction"):
        x, y, groups = banks["train", kind]
        weights = np.where(y, 3.0, 1.0) / np.sqrt(np.bincount(groups)[groups])
        reg = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=3,
            max_features=0.80,
            max_depth=16,
            random_state=49243,
            n_jobs=5,
        )
        reg.fit(x, np.column_stack([y, y]), sample_weight=weights)
        path = WORK / f"{kind}-weights.npz"
        write_atomic_npz(path, arrays(reg))
        report["weights"][kind] = digest(path)
        xv, yv, _ = banks["calibration", kind]
        with np.load(path) as d:
            score = estimates(xv, d)[:, 0]
        grid = []
        for cut in np.arange(0.05, 1, 0.01):
            drawn = score >= cut
            good = int((yv & drawn).sum())
            extra = int((~yv & drawn).sum())
            grid.append(dict(cut=round(float(cut), 2), hits=good, false=extra))
        # Evaluate camera-only nominations, prioritising precision if two thresholds tie.
        viable = [v for v in grid if v["hits"] and v["hits"] >= 2 * v["false"]]
        if viable:
            best = max(viable, key=lambda v: (v["hits"] - v["false"], -v["false"], v["cut"]))
        else:
            best = dict(cut=1.01, hits=0, false=0)
        report["threshold"][kind] = best["cut"]
        report["calibration"][kind] = dict(selected=best, curve=grid)
        print(kind, best, flush=True)
    write(CANDIDATE, report)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    fit()
