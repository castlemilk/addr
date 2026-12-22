"""Replay the original and revised pitched-face drawings on survey comparisons."""

import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from functools import cache
from types import ModuleType

from shapely.geometry import LineString, Polygon

from .. import connected_pitch_study, roof_end_surfaces
from ..fieldwork_roof_outline import fits_eave
from . import roof_cover_return_batch as batch
from .small_eave_returns import read, write


@cache
def baseline():
    path = batch.OUT / "v1-source.py.gz"
    source = gzip.decompress(path.read_bytes())
    if (
        hashlib.sha256(source).hexdigest()
        != "c899994ac7859eed6ccae841cdb894591c1321b1ca1a73cb5cf96fd2005b5b6b"
    ):
        raise ValueError("Earlier drawing source differs from the published baseline")
    module = ModuleType("scripts.ml._frozen_cover")
    module.__package__ = "scripts.ml"
    exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102
    return module


def measure(graph, area, g):
    lines = {q["id"]: LineString(q["points"]) for q in graph["lines"]}
    faces = {f["id"]: Polygon(f["ring"], f.get("holes", [])) for f in graph.get("roofFaces", [])}
    cover = next(
        (a for a in graph.get("roofAttachments", []) if Polygon(a["ring"]).equals(area)), None
    )
    return dict(
        closedCover=bool(cover and cover["id"] in faces),
        markedCover=bool(cover),
        foldsInCover=sum(q.intersects(area.buffer(-0.03 / g)) for q in lines.values()),
        facesOverCover=sum(f.intersection(area).area * g**2 > 0.0005 for f in faces.values()),
        totalFolds=len(lines),
        totalFaces=len(faces),
    )


def pitched_input(row, im, roof):
    model_key = [
        connected_pitch_study.VERSION,
        connected_pitch_study.DIGEST(connected_pitch_study.CARD),
        connected_pitch_study.DIGEST(connected_pitch_study.__file__),
    ]
    key = hashlib.sha256(
        json.dumps([model_key, row["photo"], row["ring"], row["holes"], row["g"]]).encode()
    ).hexdigest()
    cache_file = batch.WORK / "pitched-inputs" / (key + ".json")
    if not cache_file.exists():
        write(cache_file, connected_pitch_study.predict(im, roof, row["g"]))
    return read(cache_file)


def score(split):
    cohort = read(batch.OUT / f"v2-{split}.json")
    jobs = defaultdict(list)
    metrics = ("detected", "missed", "falseSinglePlane", "mixedLeftAlone")
    tallies = {name: Counter(dict.fromkeys(metrics, 0)) for name in ("before", "after")}
    kept = []
    for r in cohort["rows"]:
        if not r["surveyUsable"]:
            continue
        if r["before"] or r["after"]:
            jobs[r["region"], r["roof"]].append(r)
        else:
            for tally in tallies.values():
                tally["missed" if r["onePlane"] else "mixedLeftAlone"] += 1
    for (region, uid), rows in jobs.items():
        folder = (
            batch.aerial.WORK / region if split == "diagnostic" else batch.WORK / split / region
        )
        row = next(r for r in read(folder / "inputs.json") if r["id"] == uid)
        photos = (
            batch.WORK.parent / "rear-returns-v2/confirmation" if region == "replay84" else folder
        )
        im, views = batch.aerial.photographs(photos, row)
        opts = dict(image=im, views=views, origin=(0, 0), factor=1)
        g, roof = row["g"], Polygon(row["ring"], row["holes"])
        initial = pitched_input(row, im, roof)
        graphs = {
            name: engine.resolve(im, roof, g, initial, optics=opts)
            for name, engine in (("before", baseline()), ("after", roof_end_surfaces))
        }
        if any(
            graph.get("roofFaces") and not fits_eave(graph, roof, g) for graph in graphs.values()
        ):
            raise ValueError("The pitched drawing fails its eave or face check")
        for result in rows:
            panel = Polygon(result["corners"])
            scores = {name: measure(graph, panel, g) for name, graph in graphs.items()}
            for name, values in scores.items():
                drawn = values["closedCover"]
                key_name = (
                    ("detected" if drawn else "missed")
                    if result["onePlane"]
                    else ("falseSinglePlane" if drawn else "mixedLeftAlone")
                )
                tallies[name][key_name] += 1
            kept.append(
                dict(
                    roof=uid,
                    region=region,
                    corners=result["corners"],
                    areaM2=round(panel.area * g**2, 3),
                    **scores,
                )
            )
        write(batch.WORK / "final-drawings" / (uid + ".json"), graphs)
    path = batch.OUT / f"v2-{split}-drawings.json"
    path.write_text(
        json.dumps(
            dict(
                inputModel=connected_pitch_study.VERSION,
                baseline=baseline().VERSION,
                model=roof_end_surfaces.VERSION,
                engines=cohort["engines"],
                counts=tallies,
                checked=kept,
            ),
            indent=2,
        )
        + "\n"
    )
    print(split, tallies, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["diagnostic", "development", "heldout"])
    score(parser.parse_args().split)
    # The native inference libraries also use this shutdown path in query_scene_folds.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
