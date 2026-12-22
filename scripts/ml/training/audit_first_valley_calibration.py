"""Measure the assembled drawing on the separate calibration roofs, including abstentions."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon

from .. import first_valley_junctions as model
from . import first_valley_sources as data
from .score_wider_valleys import score
from .train_paired_valley_junctions import initialise_runtime
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import read, write


def check(row):
    uid = row["id"]
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    graph = read(data.WORK / "graphs/calibration" / (uid + ".json")).get("graph")
    if not graph:
        return dict(parentFailures=1)
    if not model.eligible(graph, roof, g):
        return dict(protected=1)
    card, *heads = model.registered()
    with (
        np.load(data.WORK / "bank/calibration" / (uid + ".npz")) as raw,
        np.load(data.WORK / "midspan/calibration" / (uid + ".npz")) as mid,
    ):
        drawing = model.drawing(
            graph, model.active(roof, graph), g, {**dict(raw), **dict(mid)}, card, heads
        )
    decision = drawing["firstValleyJunction"]
    new = [(np.asarray(q["points"]) * g).tolist() for q in decision["added"]]
    truth = dict(valley=survey_lines(row, "valley").tolist(), hip=[], ridge=[])
    s = score(truth, new, True)
    pair = decision.get("crestPair", {})
    return dict(
        eligible=1,
        drawn=s["drawn"],
        matches=s["matches"],
        false=s["false"],
        coveredM=s["coveredM"],
        crestPairRoofs=int(bool(pair)),
        crestPairMatches=s["matches"] if pair else 0,
        interveningSeamRoofs=int("edgeFitM" in pair),
        interveningSeamMatches=s["matches"] if "edgeFitM" in pair else 0,
    )


def run():
    with ProcessPoolExecutor(7, initializer=initialise_runtime) as pool:
        results = Counter()
        for result in pool.map(check, data.population("calibration")):
            results.update(result)
    write(data.OUT / "calibration-drawings.json", dict(results))
    print(dict(results))


if __name__ == "__main__":
    initialise_runtime()
    run()
