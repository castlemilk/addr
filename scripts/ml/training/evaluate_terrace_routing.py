"""Score the frozen v3 drawing and a roof-type-first drawing against separate surveys."""

import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_cover_registration as baseline
from .. import roof_form_router as routed
from .. import roof_terrace_weights as model
from . import terrace_samples as data
from .roof_cover_drawings import pitched_input
from .small_eave_returns import read, shell, write


def inputs():
    folders = [
        ("previous", p.parent) for p in sorted((data.earlier.WORK / "fresh").glob("*/inputs.json"))
    ]
    folders += [("fresh", data.WORK / "fresh" / tile) for tile in data.FRESH]
    folders += [("confirmation", data.WORK / "confirmation" / tile) for tile in data.CONFIRM]
    folders += [("final", data.WORK / "final" / tile) for tile in data.FINAL]
    seen = set()
    for split, folder in folders:
        for row in read(folder / "inputs.json"):
            if split == "previous" and not row["pair"]["accepted"]:
                continue
            if row["id"] in seen:
                raise ValueError("Repeated evaluation building")
            seen.add(row["id"])
            yield split, folder, row


def baseline_graph(job):
    cv2.setNumThreads(1)
    split, folder, row = job
    roof, g = shell(row), row["g"]
    im, peers = data.bank.aerial.photographs(folder, row)
    graph = pitched_input(row, im, roof)
    optics = dict(image=im, views=peers, factor=1, origin=(0, 0))
    result = baseline.resolve(im, roof, g, graph, optics=optics)
    if split == "previous":
        published = read(data.earlier.WORK / "line-predictions" / (folder.name + ".json"))
        if result["lines"] != published[row["id"]]["v3"]:
            raise ValueError("The v3 line drawing differs from the published comparison")
    write(data.WORK / "baseline" / (row["id"] + ".json"), result)
    return row["id"]


def previous_drawings(split=None):
    jobs = [job for job in inputs() if split is None or job[0] == split]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for n, _ in enumerate(pool.map(baseline_graph, jobs), 1):
            if n % 15 == 0:
                print(n, len(jobs), flush=True)


def routed_graph(job):
    cv2.setNumThreads(1)
    _, folder, row = job
    im, peers = data.bank.aerial.photographs(folder, row)
    roof, g = shell(row), row["g"]

    def prior():
        return read(data.WORK / "baseline" / (row["id"] + ".json"))

    graph = routed.draw(
        im,
        roof,
        g,
        prior,
        optics=dict(image=im, views=peers, factor=1, origin=(0, 0)),
        include_local_steps=False,
    )
    if not routed.envelope_ok(graph, roof, g):
        # Some historical pitched graphs intentionally carry no full face partition.
        if graph["roofForm"]["family"] != "pitched" or graph["roofFaces"] != prior()["roofFaces"]:
            raise ValueError(f"Invalid returned geometry for {row['id']}")
    write(data.WORK / "drawings" / (row["id"] + ".json"), graph)
    return row["id"]


def predictions():
    jobs = list(inputs())
    with ProcessPoolExecutor(max_workers=3) as pool:
        for n, _ in enumerate(pool.map(routed_graph, jobs), 1):
            if n % 30 == 0:
                print(n, len(jobs), flush=True)


def aggregate(rows):
    from .bench_roof_line_field import accumulated

    result = dict(roofs=len(rows), routes=dict(Counter(r["route"] for r in rows)))
    for version in ("before", "after"):
        result[version] = {
            kind: accumulated(r[version][kind] for r in rows)
            for kind in ("hip", "ridge", "valley", "step")
        }
        result[version]["folds"] = accumulated(
            result[version][k] for k in ("hip", "ridge", "valley")
        )
    return result


def score():
    import hashlib

    from . import bench_roof_line_field as bench
    from .prepare_roof_crests import surveyed_crests
    from .terrace_step_reference import surveyed_steps
    from .valley_span_metrics import measure

    rows = []
    jobs = list(inputs())
    trained = {
        r["id"]
        for subset in (
            "train",
            "steptrain",
            "annextrain",
            "validation",
            "stepvalidation",
            "annexvalidation",
            "calibrationextra",
        )
        for file in (data.WORK / subset).glob("*/inputs.json")
        for r in read(file)
    }
    if trained & {r["id"] for _, _, r in jobs}:
        raise ValueError("Evaluation set overlaps weight fitting or calibration")
    answers = {
        folder: read(folder / "answers.json") for folder in {folder for _, folder, _ in jobs}
    }
    for split, folder, row in jobs:
        uid, g = row["id"], row["g"]
        graph = read(data.WORK / "drawings" / (uid + ".json"))
        if graph["roofForm"]["releaseSha256"] != model.registered()[0]["releaseSha256"]:
            raise ValueError("Earlier checkpoint in evaluated predictions")
        old = read(data.WORK / "baseline" / (uid + ".json"))
        ans = answers[folder][uid]
        tri = np.array(ans["mesh"])
        label, share = data.surface_label(tri)
        ref = surveyed_crests(tri)
        ref["valley"] = data.bank.aerial.surveyed_valleys(tri)
        metres = {
            k: (
                np.asarray(ref[k]).reshape(-1, 2, 2) * [1, -1] + np.array(ans["pixelOrigin"]) * g
            ).tolist()
            for k in ("hip", "ridge", "valley")
        }
        true_steps = surveyed_steps(tri, ans["pixelOrigin"], g) * g
        scores = {}
        for name, drawing in (("before", old), ("after", graph)):
            values = bench.scored(metres, drawing["lines"], g)
            marks = [(np.array(q["points"]) * g).tolist() for q in drawing.get("terraceSteps", [])]
            step = measure(true_steps.tolist(), marks)
            values["step"] = dict(
                marked=len(true_steps),
                drawn=len(marks),
                matched=len(step["matches"]),
                missed=len(true_steps) - len(step["matches"]),
                false=len(marks) - len(step["matches"]),
                full=len(step["whole"]),
                coveredM=step["coveredM"],
                markedM=step["markedM"],
                unsupportedM=step["unsupportedM"],
            )
            scores[name] = values
        rows.append(
            dict(
                roof=uid,
                tile=folder.name,
                split=split,
                sourcePhoto=row["photo"],
                surveyFamily=label,
                lowSlopeAreaShare=round(share, 4),
                route=graph["roofForm"]["family"],
                facesBefore=len(old["roofFaces"]),
                facesAfter=len(graph["roofFaces"]),
                **scores,
            )
        )
    groups = {
        s + "-" + k: aggregate([r for r in rows if r["split"] == s and r["surveyFamily"] == k])
        for s in ("previous", "fresh", "confirmation", "final")
        for k in ("low", "mixed", "pitched")
    }
    frozen = read(data.earlier.OUT / "v3-fresh-lines.json")["lowPitch"]
    prior = groups["previous-low"]
    if prior["roofs"] != frozen["roofs"] or any(
        prior["before"][k] != frozen["v3"][k] for k in ("hip", "ridge", "valley")
    ):
        raise ValueError("Published 28-roof baseline changed")
    target = next(r for r in rows if r["roof"] == "ID_04C81BC9-12C9-4F66-9DA5-2844C695B5FA")
    if (
        target["before"]["hip"]["false"]
        + target["before"]["ridge"]["false"]
        + target["before"]["valley"]["false"]
        != 39
    ):
        raise ValueError("Incorrect target roof or baseline")
    result = dict(
        model=model.VERSION,
        weightsSha256=model.registered()[0]["weightsSha256"],
        releaseSha256=model.registered()[0]["releaseSha256"],
        baseline=baseline.VERSION,
        baselineEngineSha256=hashlib.sha256(Path(baseline.__file__).read_bytes()).hexdigest(),
        groups=groups,
        target=target,
        rows=rows,
    )
    write(data.OUT / "comparison.json", result)
    for key, g in groups.items():
        print(
            key,
            g["roofs"],
            g["routes"],
            *[
                [
                    (g[kind][a]["false"], g[kind][a]["missed"], g[kind][a]["coveredM"])
                    for a in ("folds", "step")
                ]
                for kind in ("before", "after")
            ],
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["baseline", "predict", "score"])
    cli.add_argument("--baseline-split", choices=["previous", "fresh", "confirmation", "final"])
    args = cli.parse_args()
    stage = args.stage
    if stage == "baseline":
        previous_drawings(args.baseline_split)
    elif stage == "predict":
        predictions()
    else:
        score()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
