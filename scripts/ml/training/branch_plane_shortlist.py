"""Ablate the final rejection gate, without changing the frozen model or its scores."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor

from . import evaluate_branch_planes as study
from .validate_valley_geographies import digest, read, write


def unfiltered(job):
    import numpy as np
    from shapely.geometry import Polygon

    row, root, folder = job
    model = study.model
    old = study.old
    uid = row["id"]
    photo = study.image(row)
    g = row["metresPerPixel"]
    b = read(root / "graphs" / (uid + ".json"))["graph"]
    shape = model.planes.base.first.active(Polygon(row["eave"]["ring"], row["eave"]["holes"]), b)
    for stage in (
        old.old.old.old.old.model,
        old.old.old.old.model,
        old.old.old.model,
        old.old.model,
        old.old.roles,
        old.model,
    ):
        b = stage.revise(b, photo, shape, g)
    if study.compact(b) != read(folder / (uid + ".json"))["before"]:
        raise ValueError("Drift")
    q = model.propose(b, photo, shape, g, model.weights()[1])
    options = model.choices(b, shape, g, q)
    if not any(item[0] != "existing" for item in options):
        return uid, []
    ctx = model.observe(b, photo, shape, g)
    x = model.describe(b, shape, g, options, ctx, q)
    if x is None:
        return uid, []
    w = model.decision_weights()
    fit, keep = (model.planes.parent.parent.parent.probability(x, w[k]) for k in ("match", "keep"))
    order = np.argsort(-(fit + 0.60 * keep + 0.15 * x[:, 0]), kind="stable")
    return uid, [
        dict(
            points=options[i][2]["points"],
            mode=options[i][0],
            arm=round(float(x[i, 0]), 5),
            match=round(float(fit[i]), 5),
            support=round(float(keep[i]), 5),
        )
        for i in order
        if options[i][0] != "existing"
    ]


def run(replication):
    import numpy as np

    from . import branch_plane_confirm as second

    root = second.WORK if replication else study.FRESH
    out = second.OUT if replication else study.OUT
    folder = root / "checked" if replication else study.FROZEN
    rows = read(root / "roster.json")
    baseline = read(out / "comparison.json")
    if digest(out / "cases.jsonl.gz") != baseline["casesSha256"]:
        raise ValueError("Changed scores")
    seal = read(root / "seal.json" if replication else folder / "seal.json")
    if len(rows) != 400 or any(
        digest(folder / (r["id"] + ".json")) != seal["drawings"][r["id"]] for r in rows
    ):
        raise ValueError("Changed drawings")
    if study.fingerprint() != read(study.OUT / "comparison.json")["model"]:
        raise ValueError("Model drift")
    with ProcessPoolExecutor(4, initializer=study.initialise_runtime) as pool:
        result = dict(pool.map(unfiltered, ((r, root, folder) for r in rows), chunksize=6))
    file = out / "shortlist.json"
    write(file, {k: v for k, v in result.items() if v})
    # No answer, height, score, or label is used in the alternate ranking.
    with gzip.open(out / "cases.jsonl.gz") as f:
        cases = {r["id"]: r for r in map(json.loads, f) if r["id"] in result}
    if set(cases) != set(result):
        raise ValueError("Incomplete alternate")
    checks = []
    for uid, c in cases.items():
        v = result[uid]
        paths = [line for line in c["before"]["lines"] if line["kind"] == "valley"]
        refs = dict(valley=(np.asarray(c["reference"]) * c["g"]).tolist(), ridge=[], hip=[])

        def metric(extra, refs=refs, paths=paths, c=c):
            return study.judge.score(refs, study.judge.metric_lines(paths + extra, c["g"]), True)

        original = c["before"]["score"]
        if original != metric([]):
            raise ValueError("Baseline mismatch")
        best = metric(v[:1])
        c["after"] = dict(score=best)
        c["changes"] = v[:1]
        if v:
            checks.append(
                dict(
                    id=uid,
                    name=c["name"],
                    family=c["before"]["family"],
                    options=len(v),
                    mode=v[0]["mode"],
                    match=v[0]["match"],
                    support=v[0]["support"],
                    gain=best["matches"] - original["matches"],
                    false=best["false"] - original["false"],
                    lengthGain=round(best["coveredM"] - original["coveredM"], 3),
                    firstHit=next(
                        (
                            i + 1
                            for i, p in enumerate(v)
                            if metric([p])["matches"] > original["matches"]
                        ),
                        "",
                    ),
                )
            )
    with (out / "shortlist.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    result = dict(
        **study.old.old.old.old.old.old.aggregate(list(cases.values())),
        anyOptionRoofs=sum(bool(c["firstHit"]) for c in checks),
        sha256=digest(file),
    )
    write(out / "relaxed.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replication", action="store_true")
    run(parser.parse_args().replication)
