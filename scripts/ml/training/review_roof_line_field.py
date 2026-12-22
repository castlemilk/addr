"""Freeze the six local predictions, then compare only independent signed interior edits."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import confirmed_roof_lines as confirmation
from .. import evaluate_valleys as signed
from .. import roof_line_field as model
from .. import scene_roof_network as scenes
from ..query_roof_line_field import trace
from ..query_small_eaves import blind
from ..roof_skeleton_events import bounded_solver
from .bench_roof_line_field import LOCAL, SHADOW, accumulated
from .roof_line_field_data import OUT, WORK
from .small_eave_returns import digest, read, write
from .valley_span_metrics import measure


def local_draw(confirmed=False):
    label = "mooroolbark-confirmed" if confirmed else "mooroolbark"
    assert digest(LOCAL) == read(SHADOW / "mooroolbark-after-seal.json")["choices"]
    prior = read(LOCAL)
    output = {}
    for r in read(signed.HUMANS)["cases"]:
        uid = r["modelObject"]
        directory = Path("data/scenes") / r["scene"]
        scene = read(directory / "latest.json")
        base = prior[uid]
        assert (
            scene["model_signature"] == r["signature"]
            and scene["image_sha256"] == r["sourceSha256"] == base["source"]
        )
        image = scenes.read_source(directory, scene)
        obj = next(o for o in scene["objects"] if o["id"] == uid)
        roof = base["outline"] or base["eave"]
        poly = Polygon(roof["ring"], roof.get("holes") or [])
        optics = {}
        g = scenes.grid(scene)[1]
        if base["eave"].get("zoom"):
            with bounded_solver():
                _, audit = blind(
                    Path("."),
                    scene,
                    image,
                    Polygon(obj["ring"], obj.get("holes") or []),
                    g,
                    stepped=True,
                    optics=optics,
                )
            assert audit.get("tiles") == base["eave"].get("tiles")
        graph = trace(image, poly, g, optics, base["lines"], confirmed=confirmed)
        output[uid] = dict(
            scene=scene["id"], source=base["source"], lines=graph["lines"], added=graph["added"]
        )
    file = WORK / (label + "-after.json")
    write(file, output)
    write(
        OUT / (label + "-seal.json"),
        dict(
            model=digest(confirmation.CARD if confirmed else model.CARD),
            parent=digest(LOCAL),
            predictions=digest(file),
        ),
    )


def local_grade(confirmed=False):
    label = "mooroolbark-confirmed" if confirmed else "mooroolbark"
    path = WORK / (label + "-after.json")
    assert read(OUT / (label + "-seal.json")) == dict(
        model=digest(confirmation.CARD if confirmed else model.CARD),
        parent=digest(LOCAL),
        predictions=digest(path),
    )
    before, after = read(LOCAL), read(path)
    rows = []
    for r, scene, obj, _, checked, _ in signed.human_cases(Path("data")):
        uid = obj["id"]
        record = read(Path("data/scenes") / scene["id"] / "review.json")
        edit = next(o for o in record["objects"] if o["id"] == r["reviewObject"])["roof_line_edits"]
        marks = signed.reviewed_segments(edit)
        frame = np.asarray(scene["pixel_to_meters"])
        rec = dict(
            id=uid,
            scene=scene["id"],
            title=scene["title"],
            complete=checked,
            added=after[uid]["added"],
            reviewSha256=r["reviewSha256"],
        )
        for key, lines in [("before", before[uid]["lines"]), ("after", after[uid]["lines"])]:
            rec[key] = {}
            for k in model.KINDS:
                p = [
                    (np.c_[line["points"], [1, 1]] @ frame).tolist()
                    for line in lines
                    if line["kind"] == k
                ]
                ref = [
                    ("valley" if name == k else "hip", pts)
                    for name, pts in marks
                    if name in model.KINDS
                ]
                m = signed.compare(ref, p, checked)
                spans = measure([q for role, q in ref if role == "valley"], p)
                rec[key][k] = dict(
                    marked=m["marked"],
                    drawn=m["drawn"],
                    matched=m["matched"],
                    missed=m["missed"],
                    false=m["confirmedFalsePositives"],
                    unresolved=m["unresolved"],
                    full=len(spans["whole"]),
                    markedM=m["markedM"],
                    coveredM=m["matchedM"],
                )
        rows.append(rec)
    summary = {
        s: {k: accumulated(r[s][k] for r in rows) for k in model.KINDS} for s in ("before", "after")
    }
    write(
        OUT / (label + "-results.json"),
        dict(roofs=len(rows), complete=sum(r["complete"] for r in rows), total=summary, cases=rows),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("draw", "grade"))
    cli.add_argument("--confirmed", action="store_true")
    args = cli.parse_args()
    if args.action == "draw":
        local_draw(args.confirmed)
    else:
        local_grade(args.confirmed)
    if sys.platform == "darwin":
        os._exit(0)
