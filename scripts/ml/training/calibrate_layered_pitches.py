"""Calibrate the actual connected drawings using separate development roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_layered_pitches as model
from . import train_branch_planes as bank
from .train_layered_pitches import MODEL, OUT, WORK, data, digest, parent, read, write
from .train_layered_strokes import TARGET
from .valley_span_metrics import measure

DEV = bank.WORK / "dev"
EVIDENCE = WORK / "dev.json"


@cache
def trees():
    with (
        np.load(MODEL.with_suffix(".npz"), allow_pickle=False) as a,
        np.load(TARGET, allow_pickle=False) as s,
    ):
        return dict(a), dict(s)


def metrics(b, g, truth):
    def score(k):
        paths = [(np.asarray(q["points"]) * g).tolist() for q in b["lines"] if q["kind"] == k]
        s = measure(truth[k], paths)
        return [len(s["matches"]), len(paths) - len(s["matches"]), s["coveredM"], s["unsupportedM"]]

    return np.array([*score("valley"), *score("ridge"), *score("hip")])


def collect_one(job):
    row, sha = job
    file = DEV / (row["id"] + ".json")
    if digest(file) != sha:
        raise ValueError("Changed development drawing")
    z = read(file)
    g = z["g"]
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    image = data.image(row)
    b = parent.parent.joint.parent.revise(z["graph"], image, shape, g)
    b = parent.parent.joint.revise(b, image, shape, g)
    b = parent.revise(b, image, shape, g)
    ctx = model.observe(b, image, shape, g)
    options = model.core.bank(ctx)
    active = model.watch(b, image, shape, g, ctx)
    if not options and not active:
        return
    tree, strokes = trees()
    truth = {role: data.survey_lines(row, role).tolist() for role in ("ridge", "hip", "valley")}
    start = metrics(b, g, truth)

    def delta(h):
        return (metrics(h, g, truth) - start).round(5).tolist()

    result = dict(id=row["id"], base=start.tolist(), checks=[], family=b["roofForm"]["family"])
    for mode in ["detail", "native"]:
        picked = []
        for info, h in model.hypotheses(b, ctx, shape, g, tree, mode, options):
            picked.append(dict(**info, d=delta(h)))
        result[mode] = picked
    for v in model.inspect_lines(active, strokes):
        result["checks"].append(
            dict(**v, d=delta({**b, "lines": [q for q in b["lines"] if q["id"] != v["id"]]}))
        )
    return result


def inputs():
    return dict(
        code=digest(Path(model.__file__)),
        features=digest(Path(model.core.__file__)),
        weights=digest(MODEL.with_suffix(".npz")),
        strokes=digest(TARGET),
        dev=digest(DEV / "seal.json"),
        parent=digest(parent.MODEL.with_suffix(".json")),
    )


def collect():
    meta = inputs()
    seal = read(DEV / "seal.json")
    jobs = [(r, seal["files"][r["id"]]) for r in data.groups()[1] if r["id"] in seal["files"]]
    rows = []
    with ProcessPoolExecutor(3, initializer=data.initialise_runtime) as pool:
        for i, r in enumerate(pool.map(collect_one, jobs, chunksize=5), 1):
            if r:
                rows.append(r)
            if i % 200 == 0:
                print(i, "calibration roofs", flush=True)
    if meta != inputs():
        raise ValueError("Changed inputs")
    write(EVIDENCE, dict(meta=meta, rows=rows, total=len(jobs)))
    print(
        len(rows),
        "eligible",
        sum(bool(r["detail"]) for r in rows),
        "pair fits",
        sum(len(r["checks"]) for r in rows),
        "template checks",
        flush=True,
    )


def tally(changes):
    a = np.asarray(changes).reshape(-1, 12)
    hit, false, length, extra, cr, crfalse, _, _, hip, hipfalse, _, _ = a.sum(0)
    return dict(
        changes=len(a),
        gains=int(hit),
        lost=int(-(a[:, 0][a[:, 0] < 0]).sum()),
        false=int(false),
        length=round(float(length), 4),
        unsupported=round(float(extra), 4),
        newRidges=int(cr),
        newHips=int(hip),
        otherFalse=int(crfalse + hipfalse),
        value=round(
            float(
                hit - 1.6 * false + 0.06 * (length - extra) + 0.24 * (cr + hip - crfalse - hipfalse)
            ),
            4,
        ),
    )


def check(p, rows, mode):
    changes = []
    for r in rows:
        q = next((z for z in r[mode] if model.route(z) and z["quality"] >= p[model.route(z)]), None)
        if q:
            changes.append(q["d"])
        elif mode == "detail":
            changes.extend(
                z["d"]
                for z in r["checks"]
                if z["support"] < p["direct"]
                and z["stroke"] < p["optical"]
                and z["normal"] < p["normal"]
            )
    return tally(changes)


def tune():
    meta = read(EVIDENCE)
    if meta["meta"] != inputs():
        raise ValueError("Rebuild calibration")
    rows = meta["rows"]

    def safe(r):
        return not r["lost"] and r["false"] <= 0 and r["length"] >= -1e-4 and r["otherFalse"] <= 0

    off = dict(direct=0, normal=0, optical=0)
    options = []
    for thresholds in product(
        [0.45, 0.52, 0.6, 0.68, 0.76, 1.5],
        [0.29, 0.35, 0.43, 0.58, 0.7, 1.5],
        [0.50, 0.58, 0.66, 0.74, 0.82, 0.9, 1.5],
    ):
        p = dict(**off, **dict(zip(("junction", "repair", "face"), thresholds, strict=True)))
        s = check(p, rows, "detail")
        if safe(s):
            options.append((p, s))
    # Where scores tie, start with a stricter fit on a blank face. On a
    # through ridge or an existing branch the structural checks also apply.
    paired, maxscore = max(
        options, key=lambda z: (z[1]["value"], z[0]["face"], -z[0]["junction"], -z[0]["repair"])
    )
    options = []
    for direct, normal, optical in product(
        [0.0, 0.04, 0.1, 0.18, 0.25, 0.4],
        [0.12, 0.2, 0.35, 0.55],
        [0.02, 0.04, 0.08, 0.12, 0.2, 0.3],
    ):
        p = {**paired, "direct": direct, "normal": normal, "optical": optical}
        s = check(p, rows, "detail")
        if safe(s):
            options.append((p, s))
    policy, final = max(options, key=lambda z: z[1]["value"])
    report = dict(
        policy=policy,
        development=meta["total"],
        eligible=len(rows),
        source=digest(EVIDENCE),
        native=check(policy, rows, "native"),
        enhanced=maxscore,
        final=final,
    )
    print(report, flush=True)
    write(OUT / "calibration.json", report)
    card = read(OUT / "trained.json")
    detail = read(OUT / "strokes.json")
    if (
        card["features"] != meta["meta"]["features"]
        or card["sha256"] != meta["meta"]["weights"]
        or detail["sha256"] != meta["meta"]["strokes"]
        or detail["features"] != card["features"]
        or card["parent"] != meta["meta"]["parent"]
    ):
        raise ValueError("Changed weights")
    write(
        MODEL.with_suffix(".json"),
        dict(
            **card,
            policy=policy,
            stroke=detail["sha256"],
            inference=meta["meta"]["code"],
            thresholds=digest(OUT / "calibration.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tune-only", action="store_true")
    if not p.parse_args().tune_only:
        collect()
    tune()
