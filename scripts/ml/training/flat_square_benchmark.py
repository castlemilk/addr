"""Freeze complete aerial-only drawings before exposing the independent survey to the scorer."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import roof_cover_registration, roof_flat_square, roof_form_router
from . import flat_square_trial as trial
from .aerial_terrace_trial import inputs
from .bench_roof_line_field import accumulated, scored
from .flat_square_layouts import surveyed
from .local_terrace_trial import metric
from .roof_cover_drawings import pitched_input
from .small_eave_returns import digest, read, write


def predict(job):
    _, folder, row = job
    im, peers, roof, g, _ = inputs(job)
    optics = dict(image=im, views=peers, origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, pitched_input(row, im, roof), optics=optics
        )

    graph = roof_form_router.draw(im, roof, g, pitched, optics=optics, include_notched=False)
    if (
        graph.get("heightSource")
        or graph.get("terraceModel", {}).get("evidence", "aerial") != "aerial"
    ):
        raise ValueError("Drawing received height data")
    if graph.get("singlePlaneModel"):
        from shapely.geometry import Polygon

        (f,) = graph["roofFaces"]
        if (
            graph["lines"]
            or graph["apexes"]
            or graph["terraceSteps"]
            or roof.symmetric_difference(Polygon(f["ring"], f["holes"])).area * g * g > 0.001
        ):
            raise ValueError("Replacement face does not exactly cover its eave")
    path = trial.WORK / "after" / (row["id"] + ".json")
    write(path, graph)
    return dict(
        roof=row["id"],
        photo=row["photo"],
        pairedPhoto=row["pair"]["sha256"] if row["pair"]["accepted"] else None,
        before=digest(trial.WORK / "before" / path.name),
        after=digest(path),
    )


def freeze():
    roster = read(trial.WORK / "frozen-roster.json")
    if roster["cardSha256"] != digest(roof_flat_square.CARD):
        raise ValueError("The release changed after enrollment")
    with ProcessPoolExecutor(6) as pool:
        drawings = []
        for d in pool.map(predict, trial.study(), chunksize=1):
            drawings.append(d)
            if len(drawings) % 50 == 0:
                print("frozen", len(drawings), flush=True)
    if sorted(d["roof"] for d in drawings) != roster["test"]:
        raise ValueError("Incomplete prediction file")
    write(trial.WORK / "frozen-drawings.json", dict(card=roster["cardSha256"], drawings=drawings))
    print("Frozen", len(drawings), flush=True)


def compare(job, seal):
    group, folder, row = job
    uid = row["id"]
    refs, steps, one, family = surveyed(row, folder)
    folds = any(refs.values())
    result = dict(
        roof=uid,
        tile=row["tile"],
        photo=row["photo"],
        pairedPhoto=seal["pairedPhoto"],
        family=family,
        cohort={"original": "28 low-slope", "reported": "Two reported"}.get(
            group, ("Confirmation " if group == trial.CONFIRM else "Fresh ") + family
        ),
        surveyedOnePlane=bool(one),
        surveyedFolds=bool(folds),
        surveyedSteps=bool(steps),
    )
    for stage in ("before", "after"):
        f = trial.WORK / stage / (uid + ".json")
        if digest(f) != seal[stage]:
            raise ValueError("An evaluated drawing changed after freeze")
        graph = read(f)
        g = row["g"]
        typed = scored(refs, graph["lines"], g)
        fold_score = accumulated(typed.values())
        s = metric(
            steps, [(np.asarray(q["points"]) * g).tolist() for q in graph.get("terraceSteps", [])]
        )
        result[stage] = dict(
            folds=fold_score,
            steps=s,
            byKind=typed,
            allLines=accumulated([fold_score, s]),
            faces=len(graph["roofFaces"]),
            obscured=bool(graph.get("singlePlaneReview")),
            newOneFace=bool(graph.get("singlePlaneModel")),
            drawing=seal[stage],
            singlePlaneEvidence=graph.get("singlePlaneModel"),
            visibilityReview=graph.get("singlePlaneReview"),
        )
    return result


def judge():
    frozen = read(trial.WORK / "frozen-drawings.json")
    if frozen["card"] != digest(roof_flat_square.CARD):
        raise ValueError("Released model differs from frozen model")
    seals = {q["roof"]: q for q in frozen["drawings"]}
    rows = [compare(j, seals[j[2]["id"]]) for j in trial.study()]
    totals = {}
    for label in sorted(set(r["cohort"] for r in rows)):
        sub = [r for r in rows if r["cohort"] == label]
        totals[label] = dict(
            roofs=len(sub),
            surveyedFolds=sum(r["surveyedFolds"] for r in sub),
            simplified=sum(r["after"]["newOneFace"] for r in sub),
            sentForVisibilityReview=sum(r["after"]["obscured"] for r in sub),
            incorrectNewOneFace=sum(
                r["after"]["newOneFace"] and not r["surveyedOnePlane"] for r in sub
            ),
            newOneFaceWithMeasuredFolds=sum(
                r["after"]["newOneFace"] and r["surveyedFolds"] for r in sub
            ),
            newOneFaceWithMeasuredSteps=sum(
                r["after"]["newOneFace"] and r["surveyedSteps"] for r in sub
            ),
            **{
                stage: {
                    k: accumulated(r[stage][k] for r in sub) for k in ("folds", "steps", "allLines")
                }
                for stage in ("before", "after")
            },
        )
    write(
        trial.OUT / "comparison.json",
        dict(
            model=read(roof_flat_square.CARD),
            drawingsSha256=digest(trial.WORK / "frozen-drawings.json"),
            summary=totals,
            roofs=rows,
        ),
    )
    for k, v in totals.items():
        print(
            k,
            v["roofs"],
            v["simplified"],
            v["incorrectNewOneFace"],
            [
                (
                    v[s]["allLines"]["false"],
                    v[s]["allLines"]["missed"],
                    v[s]["allLines"]["coveredM"],
                )
                for s in ("before", "after")
            ],
            flush=True,
        )


if __name__ == "__main__":
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "judge"))
    command = parser.parse_args().command
    (freeze if command == "freeze" else judge)()
    sys.stdout.flush()
    os._exit(0)
