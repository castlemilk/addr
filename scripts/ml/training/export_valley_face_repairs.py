"""Collect fitting-only cases where an earlier correct valley is missing from the face layout."""

import json

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .. import roof_valley_face_quality as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import fit_valley_face_cuts as fit
from . import valley_quality_roster as roster
from .fit_valley_edge_routes import agreement
from .prepare_parallel_folds import compressed, saved


def build():
    train, val = fit.data.fit.sources()
    forbidden = {r["id"] for r in saved(roster.first.last.OUT / "drawings.json.gz")}
    forbidden.update(r["id"] for r in saved(roster.first.OUT / "drawings.json.gz"))
    forbidden.update(
        r["id"] for tile in saved(roster.OUT / "footprints.json.gz").values() for r in tile
    )
    if train & (forbidden | val):
        raise ValueError("Evaluation or validation roof included in learning")
    cases = []
    for job in fit.data.fit.batches():
        if job[0] not in fit.data.fit.roster.TRAIN:
            continue
        parents = {r["id"]: r for r in saved(fit.data.cache_path(job))["rows"]}
        options = saved(fit.batch_file(job))
        if options["source"] != fit.signature(job):
            raise ValueError("Changed training supervision")
        for row in options["rows"]:
            uid = row["id"]
            if uid not in train:
                raise ValueError("Not a fitting roof")
            r = parents[uid]
            g = r["g"]
            previous = [p for p in r["previous"]["lines"] if p["kind"] == "valley"]
            native = np.asarray([q["points"] for q in row["options"]]).reshape(-1, 2, 2) * g
            earlier = (np.asarray([p["points"] for p in previous]).reshape(-1, 2, 2) * g).tolist()
            for i, j in line_match_pairs(row["truth"], earlier):
                if i in row["accepted"]:
                    continue
                mark = np.asarray(row["truth"][i]) / g
                if agreement([mark * g], native).any():
                    continue
                line = LineString(mark)
                overlaps = []
                for f in r["graph"]["roofFaces"]:
                    shape = Polygon(f["ring"], f["holes"])
                    share = shape.intersection(line).length / max(1e-9, line.length)
                    if share > 0.005:
                        overlaps.append(
                            dict(
                                face=f["id"],
                                fraction=round(share, 4),
                                endpointToBoundaryM=[
                                    round(shape.boundary.distance(Point(pt)) * g, 3) for pt in mark
                                ],
                            )
                        )
                overlaps.sort(key=lambda f: -f["fraction"])
                cases.append(
                    dict(
                        id=uid,
                        area=job[0],
                        tile=job[1],
                        input=r["input"],
                        metresPerPixel=g,
                        surveyMark=i,
                        markedPixels=mark.round(6).tolist(),
                        previousValley=previous[j],
                        intersectedFaces=overlaps,
                    )
                )
    compressed(roster.OUT / "fitting-face-repairs.json.gz", cases)
    summary = dict(
        cases=len(cases),
        roofs=len({q["id"] for q in cases}),
        multipleFaces=sum(len(q["intersectedFaces"]) > 1 for q in cases),
        fittedOnModel=model.DIGEST(model.parent.CARD),
        sourceEndpointSet=model.DIGEST(fit.data.TARGETS),
        rows=model.DIGEST(roster.OUT / "fitting-face-repairs.json.gz"),
    )
    atomic_json(roster.OUT / "fitting-face-repairs.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    build()
