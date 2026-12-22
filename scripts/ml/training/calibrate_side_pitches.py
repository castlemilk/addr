"""Measure candidate gains on the nine development tiles before opening the evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_side_pitches as model
from . import train_branch_planes as bank
from .train_side_pitches import MODEL, OUT, WORK, digest, prior, read, write
from .valley_span_metrics import measure

ROOT = bank.WORK / "dev"


def metrics(graph, g, ref):
    p = [(np.array(line["points"]) * g).tolist() for line in model.previous(graph)]
    s = measure(ref, p)
    return np.array(
        [len(s["matches"]), len(p) - len(s["matches"]), s["coveredM"], s["unsupportedM"]]
    )


def item(job):
    row, key = job
    path = ROOT / (row["id"] + ".json")
    if digest(path) != key:
        raise ValueError("Dev record changed")
    z = read(path)
    g = z["g"]
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    photo = prior.image(row)
    q = model.parent.joint.parent.revise(z["graph"], photo, shape, g)
    b = model.parent.joint.revise(q, photo, shape, g)
    ctx = model.observe(b, photo, shape, g)
    if not ctx:
        return
    with np.load(MODEL.with_suffix(".npz"), allow_pickle=False) as f:
        w = dict(f)
    h = model.parent.revise(b, photo, shape, g)
    result = model.meeting(b, ctx, shape, g, w)
    weak, alternatives = model.candidates(b, ctx, g, w)
    ref = prior.survey_lines(row, "valley").tolist()
    start = metrics(h, g, ref)
    data = dict(id=row["id"], tile=row["spatialGroup"], before=start.tolist(), withdraw=[], add=[])

    def delta(graph):
        return (metrics(graph, g, ref) - start).round(5).tolist()

    if result:
        graph, info = result
        data["junction"] = dict(**info, accepted=bool(h.get("jointPitches")), d=delta(graph))
    if h is not b:
        return data
    for line, p, s in weak:
        graph = {**b, "lines": [v for v in b["lines"] if v["id"] != line["id"]]}
        data["withdraw"].append([p, s, *delta(graph)])
    for path, p, s in alternatives:
        graph = model.base.planes.add_arm(b, shape, g, path, p)
        if graph:
            data["add"].append([p, s, *delta(graph)])
    return data


def collect():
    seal = read(ROOT / "seal.json")
    card = read(OUT / "trained.json")
    model_path = MODEL.with_suffix(".npz")
    if seal["weights"] != model.parent.joint.weights()[0]["parent"] or card["sha256"] != digest(
        model_path
    ):
        raise ValueError("Stale weights")
    jobs = [(r, seal["files"][r["id"]]) for r in prior.groups()[1] if r["id"] in seal["files"]]
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        records = [r for r in pool.map(item, jobs, chunksize=5) if r]
    print(
        len(records),
        "eligible",
        sum("junction" in r for r in records),
        "possible junctions",
        flush=True,
    )
    write(
        WORK / "dev.json",
        dict(
            model=card["sha256"],
            source=digest(ROOT / "seal.json"),
            code=digest(Path(model.__file__)),
            records=records,
        ),
    )


def tune():
    file = WORK / "dev.json"
    data = read(file)
    card = read(OUT / "trained.json")
    if (
        data["model"] != card["sha256"]
        or data["source"] != digest(ROOT / "seal.json")
        or data["code"] != digest(Path(model.__file__))
    ):
        raise ValueError("Stale development data")
    rows = data["records"]

    def assessment(policy):
        changes = []
        independent = 0
        for r in rows:
            j = r.get("junction")
            if j and model.admit(j, j["accepted"]):
                changes.append(j["d"])
                continue
            if j and j["accepted"]:
                continue
            possible = [
                q[2:] for q in r["add"] if q[0] >= policy["draw"] and q[1] >= policy["support"]
            ]
            if possible:
                independent += 1
                changes.append(possible[0])
            else:
                changes.extend(
                    q[2:] for q in r["withdraw"] if q[0] < policy["refer"] and q[1] < 0.04
                )
        a = np.array(changes).reshape(-1, 4)
        hits, false, length, extra = a.sum(0)
        return dict(
            policy=policy,
            hits=int(hits),
            false=int(false),
            covered=float(length),
            unsupported=float(extra),
            add=independent,
            lost=int((a[:, 0] < 0).sum()),
            utility=round(hits - 1.6 * false + 0.05 * (length - extra), 6),
        )

    scores = [
        assessment(dict(draw=d, support=s, refer=r))
        for d in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 1.01]
        for s in [0.25, 0.35, 0.45, 0.55]
        for r in [0, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
    ]
    safe = [r for r in scores if r["lost"] == 0 and r["covered"] >= 0 and r["false"] <= 0]
    best = max(
        safe,
        key=lambda r: (
            r["utility"],
            -r["policy"]["refer"],
            r["policy"]["draw"],
            -r["policy"]["support"],
        ),
    )
    print(best)
    report = OUT / "calibration.json"
    write(report, dict(selected=best, all=scores, eligible=len(rows), source=digest(file)))
    write(
        MODEL.with_suffix(".json"),
        dict(**card, policy=best["policy"], thresholds=digest(report), inference=data["code"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tune-only", action="store_true")
    if not p.parse_args().tune_only:
        collect()
    tune()
