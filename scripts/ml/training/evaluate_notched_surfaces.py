"""Freeze RGB drawings on identical eaves before scoring them against independent annotated geometry."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
from shapely import union_all
from shapely.geometry import Polygon

from .. import roof_form_router
from .. import roof_notched_surfaces as model
from ..evaluate_fold_retrace import HUMANS
from ..roof_terrace_evidence import RoofImage
from . import notched_surface_trial as trial
from .aerial_terrace_trial import inputs
from .notched_surface_corpus import checksum, encoded, load_split
from .small_eave_returns import digest, read, write

ROOT = Path(".")
ARMS = ("before", "unedited", "recalibrated", "edited")


def freeze_one(uid, group, photo, peer, graph, views, roof, g):
    parts = model.observations(graph, views, roof, g)
    baseline_covers = graph.get("roofAttachments", [])
    result = dict(id=uid, group=group, photo=photo, pairedPhoto=peer, drawings={})
    for arm in ARMS:
        drawing = (
            graph
            if parts is None or arm == "before"
            else model.revise(graph, views, roof, g, evidence=parts, arm=arm)
        )
        if drawing is not graph:
            if drawing.get("heightSource") or not roof_form_router.envelope_ok(drawing, roof, g):
                raise ValueError(f"Invalid RGB drawing for {uid}")
            if drawing["roofAttachments"] != baseline_covers:
                raise ValueError("Attached cover changed")
            for att in baseline_covers:
                old = next(f for f in graph["roofFaces"] if f["id"] == att["id"])
                if old not in drawing["roofFaces"]:
                    raise ValueError("Attached face changed")
            if drawing["notchedSurfaceModel"]["decision"] == "closed-main":
                faces = [Polygon(f["ring"], f["holes"]) for f in drawing["roofFaces"]]
                union = union_all(faces)
                if (
                    roof.symmetric_difference(union).area
                    + abs(sum(f.area for f in faces) - union.area)
                ) * g * g > 0.001:
                    raise ValueError("New faces must partition the supplied eave")
        file = trial.WORK / "frozen-drawings" / arm / (uid + ".json")
        write(file, drawing)
        result["drawings"][arm] = digest(file)
    return result


def freeze_swiss(job):
    group, folder, row = job
    uid = row["id"]
    im, peers, roof, g, views = inputs(job)
    source = trial.baseline_file(job)
    graph = read(source)
    views = roof_form_router.step_readers(
        views[0], im, roof, g, dict(image=im, views=peers, origin=(0, 0), factor=1)
    )
    result = freeze_one(
        uid,
        group,
        row["photo"],
        row["pair"]["sha256"] if row["pair"]["accepted"] else None,
        graph,
        views,
        roof,
        g,
    )
    if result["drawings"]["before"] != digest(source):
        raise ValueError("Frozen baseline changed")
    # Replay each modified geometry through the ordinary production entry point.
    if result["drawings"]["before"] != result["drawings"]["edited"]:
        from .. import roof_cover_registration
        from .roof_cover_drawings import pitched_input

        optics = dict(image=im, views=peers, origin=(0, 0), factor=1)
        actual = roof_form_router.draw(
            im,
            roof,
            g,
            lambda: roof_cover_registration.resolve(
                im, roof, g, pitched_input(row, im, roof), optics=optics
            ),
            optics=optics,
            include_rims=False,
        )
        out = read(trial.WORK / "frozen-drawings/edited" / (uid + ".json"))
        if out != actual:
            raise ValueError(f"Archived replay differs from live model for {uid}")
        result["checkedNormalEntry"] = True
    return result


def freeze_local(record):
    from .. import connected_pitch_study, roof_cover_registration
    from .. import scene_roof_network as scene_net
    from ..query_small_eaves import blind

    cv2.setNumThreads(1)
    folder = Path("data/scenes") / record["scene"]
    scene = read(folder / "latest.json")
    if (
        scene["model_signature"] != record["signature"]
        or scene["image_sha256"] != record["sourceSha256"]
    ):
        raise ValueError("Machine snapshot differs from the signed frame")
    obj = next(q for q in scene["objects"] if q["id"] == record["modelObject"])
    im = scene_net.read_source(folder, scene)
    roof = Polygon(obj["ring"], obj.get("holes", []))
    g = scene_net.grid(scene)[1]

    @cache
    def captures():
        optics = {}
        try:
            blind(ROOT, scene, im, roof, g, stepped=True, optics=optics)
        except OSError:
            return {}
        return optics

    @cache
    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, connected_pitch_study.predict(im, roof, g), scene["objects"], captures
        )

    graph = roof_form_router.draw(im, roof, g, pitched, optics=captures, include_notched=False)
    views = roof_form_router.step_readers(RoofImage(im, roof, g), im, roof, g, captures)
    result = freeze_one(
        obj["id"], "human-evaluation", record["sourceSha256"], None, graph, views, roof, g
    )
    actual = roof_form_router.draw(im, roof, g, pitched, optics=captures, include_rims=False)
    if actual != read(trial.WORK / "frozen-drawings/edited" / (obj["id"] + ".json")):
        raise ValueError("Mooroolbark production replay differs")
    result["checkedNormalEntry"] = True
    return result


def recipe_hash():
    from .. import (
        roof_flat_square,
        roof_surface_appearance,
        roof_template_evidence,
        roof_terrace_evidence,
    )

    modules = (
        model,
        roof_form_router,
        roof_flat_square,
        roof_surface_appearance,
        roof_template_evidence,
        roof_terrace_evidence,
    )
    return checksum(encoded({m.__name__: digest(Path(m.__file__)) for m in modules}))


def freeze():
    corpus = read(trial.WORK / "training-corpus.json")
    training = {r["id"] for group in ("train", "calibration") for r in load_split(corpus, group)}
    jobs = list(trial.evaluation())
    humans = read(HUMANS)["cases"]
    roster = [j[2]["id"] for j in jobs] + [r["modelObject"] for r in humans]
    if len(set(roster)) != len(roster) or set(roster) & training:
        raise ValueError("Duplicate or reused evaluation building")
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(freeze_swiss, jobs, chunksize=2))
        rows += list(pool.map(freeze_local, humans))
    rows.sort(key=lambda r: r["id"])
    manifest = dict(
        recipeSha256=recipe_hash(),
        cardSha256=digest(model.CARD),
        weightsSha256=model.registered()[0]["weightsSha256"],
        trainSplitSha256=corpus["splits"]["train"]["sha256"],
        rosterSha256=checksum(encoded(sorted(roster))),
        drawings=rows,
    )
    write(trial.WORK / "frozen.json", manifest)
    print(
        "sealed",
        len(rows),
        "normal replays",
        sum(r.get("checkedNormalEntry", False) for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        raise SystemExit("Expected freeze")
    os._exit(0)
