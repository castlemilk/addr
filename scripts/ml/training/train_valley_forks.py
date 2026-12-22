"""Learn the role of photographed V-shaped creases on disjoint survey tiles."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_valley_forks as model
from ..roof_shape_model import estimates
from . import first_valley_sources as data
from . import train_valley_selection as parent
from .edit_crest_weights import write_atomic_npz
from .first_valley_replay import evaluation
from .fit_roof_shapes import arrays
from .terrace_rim_learning import reference_pairs
from .train_first_valley import split_rosters
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/valley-forks")
OUT = Path("docs/mooroolbark-residential/valley-forks")


def rosters():
    groups = split_rosters()
    for part, rows in groups.items():
        for path in sorted((parent.WORK / "development" / part).glob("*/rows.json")):
            rows.extend(read(path))
    held = [r for r, _ in evaluation()] + read(data.WORK / "confirmation/roster.json")
    seen = [set(), set(), set()]
    for rows in (groups["train"], groups["calibration"], held):
        fields = [
            {r["id"].removeprefix("edit-") for r in rows},
            {r.get("spatialGroup", r.get("tile")) for r in rows},
            {r["image"]["sha256"] for r in rows},
        ]
        for prior, current in zip(seen, fields, strict=True):
            if prior & current:
                raise ValueError("Roof, tile or source frame crosses the split")
            prior.update(current)
    return groups


def sample(row, observe=model.observe):
    path = Path(row["image"]["path"])
    if digest(path) != row["image"]["sha256"]:
        raise ValueError("Source frame changed")
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    if not roof.is_valid:
        return None
    with Image.open(path) as photo:
        forks, x = observe(photo, roof, row["metresPerPixel"])
    if not len(forks):
        return None
    lines = model.arms(forks)
    target = survey_lines(row, "valley")
    val = reference_pairs(lines, target).any(1).reshape(-1, 2)
    hip = reference_pairs(lines, survey_lines(row, "hip")).any(1).reshape(-1, 2)
    return x, np.column_stack([val.all(1), val.any(1), hip.any(1)])


def collect(groups, report, key, observe):
    sets = {}
    report[key] = {}
    for split, rows in groups.items():
        with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            samples = list(pool.map(partial(sample, observe=observe), rows, chunksize=6))
        keeps = [i for i, v in enumerate(samples) if v is not None]
        x, y = [np.concatenate([samples[i][j] for i in keeps]) for j in (0, 1)]
        ids = np.repeat(keeps, [len(samples[i][0]) for i in keeps])
        sets[split] = x, y, ids
        np.savez_compressed(WORK / (key + "-" + split + ".npz"), x=x, y=y, ids=ids)
        stats = dict(
            roofs=len(rows),
            tiles=sorted({r["spatialGroup"] for r in rows}),
            withPairs=len(keeps),
            pairs=len(x),
            twoValleys=int(y[:, 0].sum()),
            oneOrMore=int(y[:, 1].sum()),
            positiveRoofs=len(np.unique(ids[y[:, 0]])),
            hipExamples=int(y[:, 2].sum()),
        )
        report[key][split] = stats
        print(split, stats, flush=True)
    return sets


def fit():
    WORK.mkdir(exist_ok=True, parents=True)
    groups = rosters()
    report = dict(version=model.VERSION, weights={})
    optical = collect(groups, report, "optical", model.observe)
    corners = collect(groups, report, "corners", model.returns)
    for name, idx in (
        ("shape", model.SHAPE),
        ("appearance", slice(None)),
        ("returns", slice(None)),
    ):
        eaves = name == "returns"
        sets = corners if eaves else optical
        x, y, ids = sets["train"]
        cx, cy, ci = sets["calibration"]
        reg = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=4 if eaves else 6,
            max_features=0.73 if eaves else 0.75,
            max_depth=12 if eaves else 14,
            random_state=317,
            n_jobs=4,
        )
        reg.fit(
            x[:, idx],
            y.astype(float),
            sample_weight=np.where(y[:, 0] & (not eaves), 12.0, 1.0)
            / np.sqrt(np.bincount(ids)[ids]),
        )
        weights = WORK / (name + ".npz")
        write_atomic_npz(weights, arrays(reg))
        report["weights"][name] = digest(weights)
        with np.load(weights) as head:
            scores = estimates(cx[:, idx], head)
        np.savez_compressed(WORK / (name + "-validation.npz"), scores=scores, y=cy, ids=ci)
        for j in (cy[:, 0], ~cy[:, 0]):
            print(
                name,
                "score quantiles",
                np.quantile(scores[j], (0.05, 0.1, 0.25, 0.5, 0.8, 0.95), axis=0).round(3),
            )
    write(WORK / "fit.json", report)
    register()


def register():
    """Choose cutoffs without any test answers. Scores are ranks, not probabilities."""
    report = read(WORK / "fit.json")
    with (
        np.load(WORK / "shape-validation.npz") as s,
        np.load(WORK / "appearance-validation.npz") as a,
    ):
        if not np.array_equal(s["ids"], a["ids"]) or not np.array_equal(s["y"], a["y"]):
            raise ValueError("Inconsistent calibration examples")
        truth = a["y"][:, 0]
        shape = s["scores"][:, 0]
        colour = a["scores"][:, 0]
        ids = a["ids"]
    policy = {}
    diagnostics = {}
    steps = np.arange(1, 41) / 40
    with np.load(WORK / "returns-validation.npz") as r:
        eaves, targets, buildings = r["scores"][:, 0], r["y"][:, 0], r["ids"]
    for name, pred, beta in (
        ("anchored", colour, 3),
        ("seed", np.maximum(shape, colour), 2),
        ("independent", colour, 0),
        ("returns", eaves, 0),
    ):
        labels, roofs = (targets, buildings) if name == "returns" else (truth, ids)
        over = pred >= steps[:, None]
        hits = over @ labels.astype(float)
        count = over.sum(1)
        if beta:
            k = np.argmax(hits / (count + beta**2 * labels.sum()))
        else:
            # Without another junction, demand zero errors on at least two calibration buildings.
            valid = [
                i for i, m in enumerate(over) if count[i] == hits[i] and len(set(roofs[m])) >= 2
            ]
            if not valid:
                policy[name] = 1.01
                continue
            k = valid[0]
        policy[name] = float(steps[k])
        diagnostics[name] = dict(
            beforeStructuralChecks=int(count[k]),
            bothValleys=int(hits[k]),
            roofs=len(set(roofs[over[k]])),
        )
    report.update(policy=policy, calibration=diagnostics)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, sha in report["weights"].items():
        weights = WORK / (name + ".npz")
        if digest(weights) != sha:
            raise ValueError("Training file changed")
        model.MODEL.with_name(f"{model.VERSION}-{name}.npz").write_bytes(weights.read_bytes())
    write(model.MODEL.with_suffix(".json"), report)
    write(OUT / "development.json", report)
    print(policy, diagnostics)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    fit()
