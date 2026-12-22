"""Calibrate true crest-pair substitutions on withheld tiles using each final drawing."""

import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from shapely.geometry import Polygon

from .. import adjacent_crest_valleys as pairs
from .. import first_valley_junctions as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import first_valley_sources as data
from .calibrate_first_valley import frozen_head
from .train_paired_valley_junctions import initialise_runtime
from .validate_valley_geographies import read, write


@cache
def crest_head():
    with np.load(data.WORK / "crests.npz") as d:
        return dict(d)


def extract(row):
    uid = row["id"]
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    graph = read(data.WORK / "graphs/calibration" / (uid + ".json")).get("graph")
    if not graph or not model.eligible(graph, roof, g):
        return None
    roof = model.active(roof, graph)
    policy = read(model.MODEL.with_suffix(".json"))["policy"]
    with (
        np.load(data.WORK / "bank/calibration" / (uid + ".npz")) as raw,
        np.load(data.WORK / "midspan/calibration" / (uid + ".npz")) as mid,
    ):
        bank = {**dict(raw), **dict(mid)}
    truth = bank["truth"].tolist()
    paths, scores, types = model.ranked(bank, *frozen_head())
    drawn = model.apply(graph, roof, g, paths, scores, types, policy)
    prior = [
        (np.asarray(q["points"]) * g).tolist() for q in drawn["lines"] if q["kind"] == "valley"
    ]
    hits = len(line_match_pairs(truth, prior))
    false = len(prior) - hits
    opt = pairs.propose(
        graph, drawn, roof, g, bank, crest_head(), read(data.WORK / "fit.json")["crestPair"]
    )
    return [
        dict(
            margin=a,
            strength=b,
            correct=int(
                bool(line_match_pairs(truth, [(np.asarray(q["lines"][-1]["points"]) * g).tolist()]))
            ),
            old=hits,
            false=false,
        )
        for a, b, q in opt
    ]


def run():
    with ProcessPoolExecutor(7, initializer=initialise_runtime) as pool:
        rs = [v for v in pool.map(extract, data.population("calibration")) if v]
    results = []
    for strength in (0.12, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for margin in (0.03, 0.07, 0.12, 0.2, 0.3, 0.45):
            true = fp = lost = 0
            for choices in rs:
                q = next(
                    (o for o in choices if o["strength"] >= strength and o["margin"] >= margin),
                    None,
                )
                if q:
                    true += q["correct"]
                    fp += 1 - q["correct"]
                    lost += q["old"] > q["correct"]
            results.append(
                dict(minimumCrest=strength, margin=margin, hits=true, false=fp, lost=int(lost))
            )
    options = [
        q for q in results if q["hits"] > 0 and q["false"] <= 2 * q["hits"] and not q["lost"]
    ]
    if options:
        best = max(
            options,
            key=lambda q: (q["hits"] - 0.6 * q["false"], q["hits"], q["minimumCrest"], q["margin"]),
        )
    else:
        best = dict(minimumCrest=1.01, margin=1.01, hits=0, false=0, lost=0)
    card = read(model.MODEL.with_suffix(".json"))
    trained = read(data.WORK / "fit.json")
    card.update(
        crestWeights=trained["crestWeights"],
        crestTrainingExamples=trained["crestTrainingExamples"],
        crestPositiveExamples=trained["crestPositiveExamples"],
        crestPair={**trained["crestPair"], **best},
    )
    shutil.copyfile(
        data.WORK / "crests.npz", model.MODEL.with_name(model.MODEL.name + "-crests.npz")
    )
    write(model.MODEL.with_suffix(".json"), card)
    write(data.OUT / "crest-pair-calibration.json", results)
    print(card["crestPair"], flush=True)


if __name__ == "__main__":
    initialise_runtime()
    run()
