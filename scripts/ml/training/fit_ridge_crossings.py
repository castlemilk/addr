"""Fit an interior-crossing decision on surveyed training roofs; select it on other areas."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import ridge_crossings as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..scene_training import atomic_json
from .continuity_cases import cases
from .measure_line_continuity import metrics
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs
from .train_line_continuity import coefficients

WORK = Path(".run/roof-ridge-crossings")
REPORT = Path("docs/mooroolbark-residential/ridge-crossings-v12-1")
SETTINGS = list(
    product(
        (0.40, 0.48, 0.55, 0.65), (0.06, 0.12, 0.18, 0.24), (0.60, 0.80, 0.92, 0.97, 0.985, 0.995)
    )
)
SETTINGS.append((0.0, 1.0, 1.0))
FIELDS = (
    "removed",
    "missedChange",
    "errorsRemoved",
    "coveredLostM",
    "surveyControlRemoved",
    "insertedRemoved",
    "inserted",
    "surveyControls",
    "partialRemoved",
    "partialControls",
)
PARENT = model.parent


def support(p, refs, g):
    target = (np.asarray(p) * g).tolist()
    labelled = (np.asarray([q for k in PARENT.KINDS for q in refs[k]]) * g).tolist()
    return coverage([target], labelled)["human"]["matchedM"]


def label(row, refs, g):
    p = row["points"]
    m = support(p, refs, g)
    length = model.parent.unit(np.asarray(p))[1] * g
    if m <= min(0.25, 0.055 * length):
        return 1
    if m >= min(0.8, 0.25 * length):
        return 0
    return None


def augmented(frame, refs, w, uid, context):
    """Inject a perpendicular proposal over a surveyed ridge. Labels come from all surveyed folds."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big"))
    actual = [
        dict(id=f"{kind}-{i}", kind=kind, points=p)
        for kind in PARENT.KINDS
        for i, p in enumerate(refs[kind])
    ]
    choices = [
        r
        for r in actual
        if r["kind"] == "ridge" and PARENT.unit(np.asarray(r["points"]))[1] * frame.g >= 4.0
    ]
    output = []
    for k in rng.permutation(len(choices))[:2]:
        ridge = choices[k]
        p = np.asarray(ridge["points"])
        axis, length = PARENT.unit(p)
        for ratio in (rng.uniform(0.30, 0.85), rng.uniform(0.85, 1.45)):
            cross = p[0] + axis * (length * rng.uniform(0.24, 0.76))
            angle = np.deg2rad(rng.uniform(69, 111))
            direction = axis * np.cos(angle) + PARENT.perpendicular(axis) * np.sin(angle)
            t = rng.uniform(0.23, 0.77)
            ends = cross + np.array([-t, 1 - t])[:, None] * ratio * length * direction
            if (
                not frame.safe.covers(LineString(ends))
                or model.interior_cross(ends, p, frame.g) is None
            ):
                continue
            bar = dict(id="inserted", kind="ridge", points=ends.tolist())
            x = model.observations(frame, bar, ridge, cross, context + [ridge, bar], w)
            y = model.observations(frame, ridge, bar, cross, context + [ridge, bar], w)
            if x is None or y is None:
                continue
            output.append(((bar, ridge, cross, x, y), label(bar, refs, frame.g)))
    return output


def collect(job):
    cv2.setNumThreads(1)
    _, w = PARENT.registered(PARENT.REGISTRATION.read_bytes())
    xx = []
    yy = []
    types = []
    ids = []
    for uid, photo, roof, g, refs, _ in cases(job):
        ids.append(uid)
        if not roof.is_valid:
            continue
        frame = model.Aerial(photo, roof, g)
        actual = PARENT.predict(photo, roof, g)
        rows = actual["reviewCrests"]
        for a, b, _, x, y in model.interactions(frame, rows, w):
            for row, left, right in ((a, x, y), (b, y, x)):
                value = label(row, refs, g)
                if value is not None:
                    xx.append(model.pair_vector(left, right))
                    yy.append(value)
                    types.append("observed")
        for (_, _, _, x, y), value in augmented(frame, refs, w, uid, rows["lines"]):
            if value is not None:
                xx.append(model.pair_vector(x, y))
                yy.append(value)
                types.append("inserted")
            xx.append(model.pair_vector(y, x))
            yy.append(0)
            types.append("surveyed")
    print("train", job[0], len(ids), len(yy), flush=True)
    return xx, yy, types, ids


def train(workers):
    from collections import Counter

    batch = [j for j in jobs("train") if j[1] == "bern"]
    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(collect, batch))
    x, y, groups, ids = ([r for a in areas for r in a[i]] for i in range(4))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate training roof")
    weights, bias = coefficients(np.asarray(x), np.array(y), optical=False)
    WORK.mkdir(parents=True, exist_ok=True)
    atomic_json(
        WORK / "fit.json",
        dict(
            weights=weights.tolist(),
            bias=float(bias),
            trainIds=sorted(ids),
            training=dict(
                roofs=len(ids),
                areas=batch,
                examples=dict(Counter(groups)),
                safe=int(sum(y)),
                protect=len(y) - sum(y),
            ),
        ),
    )


def calibrate_area(job):
    cv2.setNumThreads(1)
    fit = json.loads((WORK / "fit.json").read_bytes())
    _, w = PARENT.registered(PARENT.REGISTRATION.read_bytes())
    policies = [
        dict(weights=fit["weights"], bias=fit["bias"], maxArm=a, margin=m, threshold=t)
        for a, m, t in SETTINGS
    ]
    counts = np.zeros((len(policies), len(FIELDS)))
    ids = []
    for uid, photo, roof, g, refs, cls in cases(job):
        ids.append(uid)
        if not roof.is_valid:
            continue
        frame = model.Aerial(photo, roof, g)
        drawing = PARENT.predict(photo, roof, g)
        for layer in (drawing, drawing["reviewCrests"]):
            actual = model.interactions(frame, layer, w)
            if not actual:
                continue
            cache = {}
            old = metrics(refs, layer["lines"], "ridge", g, cls is None, cls, cache)[0]
            for j, r in enumerate(policies):
                chosen = model.decisions(actual, r)
                if not chosen:
                    continue
                kept = [row for row in layer["lines"] if row["id"] not in chosen]
                new = metrics(refs, kept, "ridge", g, cls is None, cls, cache)[0]
                counts[j, :4] += [
                    len(chosen),
                    new["missed"] - old["missed"],
                    old["wrong"] - new["wrong"],
                    old["coveredM"] - new["coveredM"],
                ]
        if cls is None:
            for pair, label_value in augmented(
                frame, refs, w, uid, drawing["reviewCrests"]["lines"]
            ):
                for j, r in enumerate(policies):
                    dropped = model.decisions([pair], r)
                    counts[j, 4:] += [
                        int(pair[1]["id"] in dropped),
                        int(label_value == 1 and "inserted" in dropped),
                        int(label_value == 1),
                        1,
                        int(label_value == 0 and "inserted" in dropped),
                        int(label_value == 0),
                    ]
    print("validation", job[0], len(ids), flush=True)
    return (job, ids, counts)


def reported_case(fit):
    """Development acceptance only. Its imagery and marks never enter the fitted weights."""
    from PIL import Image
    from shapely.geometry import Polygon

    root = REPORT.parent
    case = json.loads((root / "cambridge-hips/detector-input.json").read_bytes())
    src = root / "cambridge-hips/original.png"
    if digest(src) != case["sourceSha256"]:
        raise ValueError("The original Cambridge photo changed")
    with Image.open(src) as im:
        frame = model.Aerial(
            im.convert("RGB"), Polygon(case["eave"]["ring"], case["eave"]["holes"]), case["gsd"]
        )
    old = json.loads((root / "roof-line-continuity-v12/cambridge.json").read_bytes())["after"]
    _, w = PARENT.registered(PARENT.REGISTRATION.read_bytes())
    pairs = model.interactions(frame, old["reviewCrests"], w)
    return [
        set(model.decisions(pairs, {**fit, "maxArm": a, "margin": m, "threshold": t}))
        == {"wing-ridge-2"}
        for a, m, t in SETTINGS
    ]


def calibrate(workers):
    fit = json.loads((WORK / "fit.json").read_bytes())
    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(calibrate_area, jobs("validation")))
    ids = [("Bern" if a[0][1] == "bern" else "Christchurch", uid) for a in areas for uid in a[1]]
    train_ids = set(fit["trainIds"])
    if len(set(ids)) != len(ids) or any(r == "Bern" and uid in train_ids for r, uid in ids):
        raise ValueError("Crossing validation overlaps training")
    c = sum(a[2] for a in areas)
    atomic_json(
        WORK / "validation-grid.json",
        dict(fields=FIELDS, options=SETTINGS, counts=np.round(c, 6).tolist()),
    )
    # Prefer clearing confirmed errors; require all measured matches and anchored controls to survive.
    accept = reported_case(fit)
    allowed = [
        i
        for i, row in enumerate(c)
        if accept[i] and row[1] <= 0 and row[2] >= 0 and row[3] < 0.05 and row[4] == 0
    ]
    if not allowed:
        raise ValueError("No crossing policy preserved validation references")
    best = max(
        allowed,
        key=lambda i: (
            c[i, 2],
            -c[i, 8],
            c[i, 5],
            -c[i, 3],
            SETTINGS[i][2],
            SETTINGS[i][1],
            -SETTINGS[i][0],
        ),
    )
    a, m, t = SETTINGS[best]
    parameters = dict(weights=fit["weights"], bias=fit["bias"], maxArm=a, margin=m, threshold=t)
    checksum = model.checkpoint(parameters)
    card = dict(
        version=model.VERSION,
        features=list(model.FEATURES),
        **parameters,
        checkpointSha256=checksum,
        parentRegistrationSha256=digest(PARENT.REGISTRATION),
        sourceSha256=digest(Path(model.__file__)),
        training=fit["training"],
        developmentCase="Reported Cambridge crossbar removed, other archived predictions retained",
        validation=dict(
            roofs=len(ids),
            areas=[a[0] for a in areas],
            fields=FIELDS,
            options=SETTINGS,
            counts=np.round(c, 6).tolist(),
            chosen=best,
        ),
    )
    atomic_json(model.REGISTRATION, card)
    atomic_json(
        WORK / "development.json",
        dict(train=[["Bern", uid] for uid in fit["trainIds"]], validation=ids),
    )
    print("policy", SETTINGS[best], dict(zip(FIELDS, c[best], strict=True)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("train", "calibrate"))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    (train if args.action == "train" else calibrate)(args.workers)
