"""Freeze new and archived draws before consulting the survey on any unseen roof."""

import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

from shapely.geometry import Polygon

from .. import roof_form_router as router
from .. import roof_terrace_rims as model
from ..evaluate_fold_retrace import HUMANS
from ..roof_terrace_evidence import RoofImage
from . import terrace_rim_learning as learning
from . import terrace_rim_trial as trial
from .aerial_terrace_trial import inputs
from .notched_surface_corpus import checksum, encoded
from .small_eave_returns import digest, read, write

PRODUCTION_CARD = model.CARD
STAGED_CARD = trial.WORK / "checkpoint" / PRODUCTION_CARD.name


def use_staged():
    model.CARD = STAGED_CARD
    model.registered.cache_clear()
    model.field_bytes.cache_clear()
    if hasattr(model._worker, "net"):
        del model._worker.net


def register():
    use_staged()
    model.CARD.parent.mkdir(parents=True, exist_ok=True)
    policy = read(trial.WORK / "policy.json")
    meta = dict(
        version=model.VERSION,
        automatic=False,
        requireExistingStep=True,
        parentWeights=policy["parentWeights"],
        policy=policy["chosen"],
        calibrationSha256=digest(trial.WORK / "policy.json"),
        fitRosterSha256=digest(trial.WORK / "field-fit.json"),
        selectorSplitSha256=digest(trial.WORK / "selector-training.jsonl"),
        purpose="RGB-only provisional terrace boundaries; no edits to signed or measured geometry",
    )
    for file, suffix, key in [
        ("weights.npz", "npz", "weightsSha256"),
        ("terrace-field.onnx", "onnx", "fieldSha256"),
    ]:
        path = trial.WORK / file
        sha = meta[key] = digest(path)
        target = model.CARD.with_name(f"{model.VERSION}.{sha[:12]}.{suffix}")
        if not target.exists():
            shutil.copyfile(path, target)
        if digest(target) != sha:
            raise ValueError("Checkpoint collision")
    write(model.CARD, meta)


@cache
def parent_drawings():
    rows = read(trial.BASE_RUN / "frozen.json")["drawings"]
    new = read(trial.WORK / "fresh-baseline.json")["drawings"]
    return {
        **{r["id"]: r["drawings"]["edited"] for r in rows},
        **{r["id"]: r["drawing"] for r in new},
    }


def seal(uid, group, photo, peer, views, roof, g):
    source = (
        trial.WORK / "before"
        if group in (trial.FRESH, trial.CONFIRM)
        else trial.previous.WORK / "frozen-drawings/edited"
    ) / (uid + ".json")
    if digest(source) != parent_drawings()[uid]:
        raise ValueError("Frozen baseline changed")
    base = read(source)
    family = base.get("roofForm", {}).get("family", "unresolved")
    parts = model.observations_for_graph(base, views, roof, g)
    row = dict(id=uid, group=group, photo=photo, pairedPhoto=peer, drawings={})
    for arm, graph in [
        ("before", base),
        ("unedited", model.apply(base, family, roof, g, parts, edited=False)),
        ("after", model.apply(base, family, roof, g, parts)),
    ]:
        if graph is not base:
            if (
                graph["lines"] != base["lines"]
                or graph.get("apexes") != base.get("apexes")
                or not router.envelope_ok(graph, roof, g)
            ):
                raise ValueError("Rim changed a fold or crossed a supplied eave")
        file = trial.WORK / "sealed" / arm / (uid + ".json")
        write(file, graph)
        row["drawings"][arm] = digest(file)
    return row


def swiss(job):
    group, _, r = job
    im, peers, roof, g, _ = inputs(job)
    opts = dict(image=im, views=peers, origin=[0, 0], factor=1)
    views = router.step_readers(RoofImage(im, roof, g), im, roof, g, opts)
    row = seal(
        r["id"],
        group,
        r["photo"],
        r["pair"]["sha256"] if r["pair"]["accepted"] else None,
        views,
        roof,
        g,
    )
    if row["drawings"]["before"] != row["drawings"]["after"]:
        if trial.old_drawing(job, include_rims=True) != read(
            trial.WORK / "sealed/after" / (r["id"] + ".json")
        ):
            raise ValueError("Live router replay differs: " + r["id"])
        row["checkedNormalEntry"] = True
    return row


def local(record):
    from .. import connected_pitch_study, roof_cover_registration
    from .. import scene_roof_network as scene_net
    from ..query_small_eaves import blind

    folder = Path("data/scenes") / record["scene"]
    scene = read(folder / "latest.json")
    if (
        scene["image_sha256"] != record["sourceSha256"]
        or scene["model_signature"] != record["signature"]
    ):
        raise ValueError("Human reference frame changed")
    obj = next(o for o in scene["objects"] if o["id"] == record["modelObject"])
    im = scene_net.read_source(folder, scene)
    g = scene_net.grid(scene)[1]
    roof = Polygon(obj["ring"], obj.get("holes", []))

    @cache
    def captures():
        info = {}
        try:
            blind(Path("."), scene, im, roof, g, stepped=True, optics=info)
        except OSError:
            return {}
        return info

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, connected_pitch_study.predict(im, roof, g), scene["objects"], captures
        )

    views = router.step_readers(RoofImage(im, roof, g), im, roof, g, captures)
    row = seal(obj["id"], "human-evaluation", record["sourceSha256"], None, views, roof, g)
    live = router.draw(im, roof, g, pitched, optics=captures, include_rims=True)
    if live != read(trial.WORK / "sealed/after" / (row["id"] + ".json")):
        raise ValueError("Local router replay differs")
    row["checkedNormalEntry"] = True
    return row


def freeze():
    use_staged()
    jobs = [
        *trial.previous.evaluation(),
        *trial.previous.prior.rows(trial.FRESH),
        *trial.previous.prior.rows(trial.CONFIRM),
    ]
    ids = [j[2]["id"] for j in jobs]
    humans = read(HUMANS)["cases"]
    ids.extend(r["modelObject"] for r in humans)
    seen = {r["id"] for part in ("train", "calibration") for r in learning.records(part)}
    with (trial.WORK / "selector-training.jsonl").open() as f:
        additional = {r["id"] for r in map(json.loads, f)}
    if len(ids) != len(set(ids)) or set(ids) & (seen | additional) or seen & additional:
        raise ValueError("Training/evaluation leakage")
    with ProcessPoolExecutor(6, initializer=use_staged) as pool:
        rows = list(pool.map(swiss, jobs, chunksize=3))
        rows += list(pool.map(local, humans))
    rows.sort(key=lambda r: r["id"])
    record = dict(
        model=model.VERSION,
        policy=digest(trial.WORK / "policy.json"),
        weights=digest(trial.WORK / "weights.npz"),
        field=digest(trial.WORK / "terrace-field.onnx"),
        trainingRoster=checksum(encoded(sorted(seen | additional))),
        parentRun=trial.BASE_RUN.name,
        routing={"requireExistingStep": model.registered()[0].get("requireExistingStep", False)},
        roster=checksum(encoded(sorted(ids))),
        drawings=rows,
    )
    write(trial.WORK / "frozen.json", record)
    print(
        "sealed",
        len(rows),
        "ordinary entry replays",
        sum(r.get("checkedNormalEntry", False) for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    {"register": register, "freeze": freeze}[sys.argv[1]]()
    os._exit(0)
