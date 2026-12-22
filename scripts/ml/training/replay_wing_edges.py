"""Freeze the wider frame forecasts before comparing against the saved edits."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.affinity import translate

from ..roof_wing_edges import refit
from . import replay_corner_completion as base
from .train_wing_edges import EARLIER, OUT, digest, read, roster, survey, weights, write


def predict():
    cv2.setNumThreads(1)
    ids = base.splits()
    params = weights()
    inputs = read(base.ASSOCIATION / "predictions.json")
    source = read(base.PREV / "predictions.json")
    prior = read(EARLIER / "predictions.json")
    if (
        prior["model"] != digest(EARLIER / "model.json")
        or prior["base"] != digest(EARLIER.parent / "predictions.json")
        or inputs["source"] != digest(base.PREV / "predictions.json")
        or inputs["rows"].keys() != source["rows"].keys()
        or len(inputs["rows"]) != prior["rows"]
    ):
        raise ValueError("Changed cohort or predictions")
    changes = dict(prior["changes"])
    for k, row in inputs["rows"].items():
        src = source["rows"][k]
        path = base.PREV / src["frame"]["src"]
        off = row["origin"]
        if k in ids or digest(path) != row["source"] or src["frame"]["offset"] != off:
            raise ValueError("Invalid source")
        # No further change to a multi-level outline or a completed corner.
        if row["parts"] or k in changes:
            continue
        p = translate(base.polygon(row["footprint"]), *off)
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        answer = refit(p, rgb, src["g"], params)
        if answer:
            shape, reason = answer
            changes[k] = dict(
                photo=row["source"],
                outline=(np.asarray(shape.exterior.coords) - off).tolist(),
                evidence=reason,
            )
            print(k, reason)
    write(
        OUT / "predictions.json",
        dict(
            rows=len(inputs["rows"]),
            changes=changes,
            base=digest(EARLIER / "predictions.json"),
            model=digest(OUT / "model.json"),
        ),
    )


def score():
    base.score(OUT, EARLIER)


def start():
    global params
    cv2.setNumThreads(1)
    params = weights()


def intact(row):
    data = survey(row)
    if not data or row["reference"]["policy"] not in ("intact", "separate"):
        return
    p, _, rgb, g, _ = data
    changed = refit(p, rgb, g, params)
    result = dict(id=row["input"]["id"])
    if changed:
        poly, reason = changed
        result.update(
            added=poly.difference(p).area * g * g,
            cut=p.difference(poly).area * g * g,
            evidence=reason,
        )
    return result


def controls():
    base.splits()
    data = {}
    prior = read(EARLIER / "benchmark.json")
    with ProcessPoolExecutor(5, initializer=start) as pool:
        for group in base.GROUPS[2:]:
            results = [
                v for v in pool.map(intact, (s for _, s in roster(group)), chunksize=12) if v
            ]
            if len(results) != prior["groups"][group]["roofs"]:
                raise ValueError("Survey split changed")
            data[group] = dict(roofs=len(results), changes=[v for v in results if "added" in v])
            print(group, len(results), len(data[group]["changes"]))
    write(OUT / "controls.json", dict(groups=data, model=digest(OUT / "model.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {"predict": predict, "score": score, "controls": controls}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
