"""An address-disjoint trial for photographic terrace steps on locally flat roof sections."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import terrace_samples as data
from .small_eave_returns import read, shell, write

WORK = Path(".run/local-terrace-steps")
OUT = data.OUT.parent / "local-terrace-steps"
TILES = ("2697-1245", "2745-1254", "2576-1183", "2664-1259", "2682-1224")
CONFIRM_TILES = ("2667-1257", "2696-1246", "2689-1283", "2592-1246", "2613-1268")
TARGET = "ID_04C81BC9-12C9-4F66-9DA5-2844C695B5FA"


def enroll(confirmation=False):
    name, tiles = ("localstepconfirm", CONFIRM_TILES) if confirmation else ("localstepfresh", TILES)
    excluded = data.reserved() | data.bank.previous_roofs()
    for root in (data.WORK, data.bank.WORK):
        for path in root.glob("*/*/inputs.json"):
            if path.parent.parent.name != name:
                excluded.update(r["id"] for r in read(path))
    if set(tiles) & (set(data.TRAIN) | set(data.CALIBRATE)):
        raise ValueError("Evaluation and learning regions overlap")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(data.new_tile, [(name, t, excluded) for t in tiles]):
            print(result, flush=True)


def jobs(confirmation=False):
    if confirmation:
        for tile in CONFIRM_TILES:
            folder = data.WORK / "localstepconfirm" / tile
            for row in read(folder / "inputs.json"):
                yield "confirmation", folder, row
        return
    original = {
        r["roof"]
        for r in read(data.OUT / "comparison.json")["rows"]
        if r["split"] == "previous" and r["surveyFamily"] == "low"
    }
    assert len(original) == 28
    for f in (data.earlier.WORK / "fresh").glob("*/inputs.json"):
        for r in read(f):
            if r["id"] in original:
                yield "original", f.parent, r
    for t in TILES:
        folder = data.WORK / "localstepfresh" / t
        for r in read(folder / "inputs.json"):
            yield "fresh", folder, r


def before(job):
    from .. import roof_cover_registration, roof_form_router
    from .roof_cover_drawings import pitched_input

    group, folder, row = job
    cv2.setNumThreads(1)
    dest = WORK / "before" / (row["id"] + ".json")
    if dest.exists():
        return
    if group == "original":
        graph = read(data.WORK / "drawings" / dest.name)
    else:
        im, peers = data.bank.aerial.photographs(folder, row)
        roof, g = shell(row), row["g"]
        optic = dict(image=im, views=peers, origin=(0, 0), factor=1)

        def pitched():
            return roof_cover_registration.resolve(
                im, roof, g, pitched_input(row, im, roof), optics=optic
            )

        graph = roof_form_router.draw(im, roof, g, pitched, optics=optic, include_local_steps=False)
    write(dest, graph)


def run(stage, confirmation=False):
    if stage == "enroll":
        enroll(confirmation)
        return
    if stage == "score":
        score()
        return
    f = {"before": before, "predict": predict}.get(stage)
    if f is None:
        raise ValueError(stage)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n, _ in enumerate(pool.map(f, list(jobs(confirmation))), 1):
            if n % 20 == 0:
                print(n, flush=True)


def predict(job):
    from .. import roof_local_terraces as model
    from ..roof_terrace_evidence import RoofImage
    from .fit_terrace_relief import surface

    group, folder, row = job
    cv2.setNumThreads(1)
    im, peers = data.bank.aerial.photographs(folder, row)
    roof, g = shell(row), row["g"]
    readers = [RoofImage(v, roof, g) for v in [im, *peers]]
    before_graph = read(WORK / "before" / (row["id"] + ".json"))
    for treatment, grid in (("aerial", None), ("heights", surface(row))):
        from shapely import union_all
        from shapely.geometry import LineString, Polygon

        # Reuse exactly the cached, image-only v1 result that main inference passes to revise().
        if readers[0].features() is not None and not before_graph.get("heightSource"):
            graph = model.revise(
                before_graph, before_graph["roofForm"]["family"], readers, roof, g, surface=grid
            )
        else:
            graph = before_graph
        if before_graph["lines"] != graph["lines"] or before_graph["apexes"] != graph["apexes"]:
            raise ValueError("A terrace changed a crease or its nodes")
        if not all(
            roof.buffer(0.0005 / g).covers(LineString(a["points"]))
            for a in graph.get("terraceSteps", [])
        ):
            raise ValueError("A step leaves the roof outline")
        if (
            graph["roofForm"]["family"] == "low-slope"
            and graph["roofFaces"] != before_graph["roofFaces"]
        ):
            faces = [Polygon(f["ring"], f.get("holes", [])) for f in graph["roofFaces"]]
            if union_all(faces).symmetric_difference(roof).area * g * g > 0.005:
                raise ValueError("Terraces do not partition the footprint")
        write(WORK / treatment / (row["id"] + ".json"), graph)


def metric(ref, marks):
    from .valley_span_metrics import measure

    value = measure(ref, marks)
    return dict(
        marked=len(ref),
        drawn=len(marks),
        matched=len(value["matches"]),
        missed=len(ref) - len(value["matches"]),
        false=len(marks) - len(value["matches"]),
        full=len(value["whole"]),
        coveredM=value["coveredM"],
        markedM=value["markedM"],
        unsupportedM=value["unsupportedM"],
    )


def score():
    from .. import roof_local_terraces as model
    from .bench_roof_line_field import accumulated, scored
    from .prepare_roof_crests import surveyed_crests
    from .small_eave_returns import digest
    from .terrace_step_reference import surveyed_steps
    from .valley_span_metrics import measure

    split = read(WORK / "fit.json")
    used = [set(split[k]["ids"]) for k in ("fit", "calibration")]
    study = [*jobs(), *jobs(True)]
    held = {r["id"] for _, _, r in study}
    if len(held) != len(study) or held & (used[0] | used[1]) or used[0] & used[1]:
        raise ValueError("An evaluation roof was reused")
    previous_ids = data.reserved() | data.bank.previous_roofs()
    for base in (data.WORK, data.bank.WORK):
        for p in base.glob("*/*/inputs.json"):
            if p.parent.parent.name not in ("localstepfresh", "localstepconfirm"):
                previous_ids.update(r["id"] for r in read(p))
    if {r["id"] for group, _, r in study if group != "original"} & previous_ids:
        raise ValueError("A fresh roof appeared in an earlier panel")
    surveys = {folder: read(folder / "answers.json") for _, folder, _ in study}
    rows = []
    weights = model.registered()[0]["weightsSha256"]
    for group, folder, row in study:
        uid, g = row["id"], row["g"]
        a = surveys[folder][uid]
        tri = np.asarray(a["mesh"])
        origin = np.asarray(a["pixelOrigin"])
        gold = surveyed_steps(tri, origin, g) * g
        crest = surveyed_crests(tri)
        crest["valley"] = data.bank.aerial.surveyed_valleys(tri)
        refs = {
            k: (np.array(crest[k]).reshape(-1, 2, 2) * [1, -1] + origin * g).tolist()
            for k in ("ridge", "hip", "valley")
        }
        label, share = data.surface_label(tri)
        q = dict(
            roof=uid,
            group=group,
            referenceFamily=label,
            lowSlopeShare=round(share, 4),
            tile=row["tile"],
            photoSha256=row["photo"],
        )
        stages = {}
        for stage in ("before", "aerial", "heights"):
            graph = read(WORK / stage / (uid + ".json"))
            marks = [(np.asarray(v["points"]) * g).tolist() for v in graph.get("terraceSteps", [])]
            result = metric(gold.tolist(), marks)
            if stage == "before":
                fold = scored(refs, graph["lines"], g)
                q.update(
                    folds=accumulated(fold[k] for k in ("ridge", "hip", "valley")), foldsByType=fold
                )
            if (
                stage != "before"
                and graph.get("terraceModel", {}).get("weightsSha256", weights) != weights
            ):
                raise ValueError("Predictions were made with different weights")
            stages[stage] = dict(steps=result, faces=len(graph["roofFaces"]), drawnSteps=marks)
            if stage == "heights":
                q["laserUsed"] = (
                    graph.get("terraceModel", {}).get("evidence") == "aerial and registered heights"
                )
        if uid == TARGET:
            from shapely.geometry import LineString

            from ..roof_end_surfaces import projections
            from ..roof_terrace_relief import Relief
            from .fit_terrace_relief import surface

            shortest = gold[np.argmin(np.linalg.norm(gold[:, 0] - gold[:, 1], axis=1))]
            platform = LineString(shortest)
            for v in stages.values():
                local = [p for p in v["drawnSteps"] if platform.distance(LineString(p)) <= 0.5]
                v["platform"] = metric([shortest.tolist()], local)
            roof = shell(row)
            height = Relief(surface(row), roof, g)
            mouths = np.stack([v[[0, 3]] for v in projections(roof, g)])
            evidence = height.features(mouths)
            q["platformChecks"] = [
                dict(
                    joinPixels=p.tolist(),
                    medianHeightJumpM=round(float(x[1]), 3),
                    stations=13,
                    sampledFraction=float(x[0]),
                    studyEdge=platform.distance(LineString(p * g)) <= 0.5,
                )
                for p, x in zip(mouths, evidence, strict=True)
            ]
        q.update(stages)
        rows.append(q)
    groups = {}
    for group in (
        "original-low",
        "fresh-mixed",
        "fresh-pitched",
        "fresh-low",
        "confirmation-low",
        "confirmation-mixed",
        "confirmation-pitched",
    ):
        members = [r for r in rows if r["group"] + "-" + r["referenceFamily"] == group]
        summary = dict(
            roofs=len(members),
            laserUsed=sum(r["laserUsed"] for r in members),
            folds=accumulated(r["folds"] for r in members),
        )
        for name in ("before", "aerial", "heights"):
            summary[name] = accumulated(r[name]["steps"] for r in members)
        groups[group] = summary
    baseline = groups["original-low"]
    if (
        baseline["roofs"],
        baseline["before"]["missed"],
        baseline["before"]["false"],
        baseline["before"]["coveredM"],
        baseline["folds"]["false"],
    ) != (28, 95, 0, 44.5224, 212):
        raise ValueError("Published baseline does not reproduce")
    simple = [
        r
        for r in rows
        if r["group"] != "original"
        and r["referenceFamily"] == "pitched"
        and not r["before"]["steps"]["marked"]
    ]
    controls = dict(
        roofs=len(simple),
        falseSteps={
            k: sum(r[k]["steps"]["false"] for r in simple) for k in ("before", "aerial", "heights")
        },
    )
    from .fit_local_terraces import flat_flank

    mixed = [r for r in rows if r["group"] != "original" and r["referenceFamily"] == "mixed"]
    local = []
    for q in mixed:
        _, folder, row = next(j for j in study if j[2]["id"] == q["roof"])
        a = surveys[folder][q["roof"]]
        tri = np.asarray(a["mesh"])
        g = row["g"]
        ref = surveyed_steps(tri, a["pixelOrigin"], g)
        flat = flat_flank(ref, tri, a["pixelOrigin"], g)
        sub = {
            "roof": q["roof"],
            "group": q["group"],
            "flatReferences": int(flat.sum()),
            "allReferences": len(ref),
        }
        for name in ("before", "aerial", "heights"):
            marks = q[name]["drawnSteps"]
            matched = measure((ref * g).tolist(), marks)["matches"]
            sub[name] = dict(
                matched=int(flat[matched].sum()) if matched else 0,
                coveredM=measure((ref[flat] * g).tolist(), marks)["coveredM"],
            )
        local.append(sub)
    import hashlib
    import json

    from .. import roof_terrace_weights as previous

    report = dict(
        model=model.VERSION,
        weightsSha256=weights,
        releaseSha256=digest(model.CARD),
        previousReleaseSha256=digest(previous.CARD),
        inferenceSha256={
            name: digest(model.CARD.parents[2] / name)
            for name in (
                "roof_form_router.py",
                "roof_local_terraces.py",
                "roof_terrace_relief.py",
                "roof_terrace_extents.py",
                "roof_terrace_platforms.py",
            )
        },
        drawingChecksums={
            stage: hashlib.sha256(
                json.dumps(
                    sorted(
                        (row["roof"], digest(WORK / stage / (row["roof"] + ".json")))
                        for row in rows
                    )
                ).encode()
            ).hexdigest()
            for stage in ("before", "aerial", "heights")
        },
        training=split,
        groups=groups,
        simplePitched=controls,
        localMixed=local,
        target=next(r for r in rows if r["roof"] == TARGET),
        rows=rows,
    )
    write(OUT / "comparison.json", report)
    for k, v in groups.items():
        print(
            k,
            v["roofs"],
            v["laserUsed"],
            [
                [v[n][m] for m in ("missed", "false", "coveredM", "full")]
                for n in ("before", "aerial", "heights")
            ],
            flush=True,
        )
    print(
        "target",
        [
            (k, report["target"][k]["steps"], report["target"][k]["faces"])
            for k in ("before", "aerial", "heights")
        ],
        flush=True,
    )


if __name__ == "__main__":
    import os
    import sys

    run(sys.argv[1], "--confirmation" in sys.argv)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
