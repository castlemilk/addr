"""Score a frozen proposal stage, preserving earlier manual-review candidates."""

import argparse
from itertools import islice

import cv2
import numpy as np
from shapely.affinity import translate

from ..roof_turns import batch
from . import replay_corner_completion as base
from .train_roof_turns import OUT, PRIOR, device, digest, profile_net, read, weights, write
from .train_step_chain import roster, survey


def infer(stream):
    cv2.setNumThreads(1)
    dev = device()
    primary = profile_net().to(dev)
    net = weights().to(dev)
    limit = read(OUT / "model.json")["limit"]
    head = read(OUT / "selector.json")
    if head["model"] != digest(OUT / "model.json"):
        raise ValueError("Stale turn selector")
    while group := list(islice(stream, 24)):
        ids, data = zip(*group, strict=True)
        yield from zip(ids, batch(data, primary, net, limit, head), strict=True)


def predict():
    excluded = base.splits()
    inputs = read(base.ASSOCIATION / "predictions.json")
    source = read(base.PREV / "predictions.json")
    prior = read(PRIOR / "predictions.json")
    if (
        prior["model"] != digest(PRIOR / "model.json")
        or prior["base"] != digest(PRIOR.parent / "predictions.json")
        or prior["contacts"] != digest(PRIOR / "contacts.json")
        or inputs["source"] != digest(base.PREV / "predictions.json")
        or inputs["rows"].keys() != source["rows"].keys()
        or len(inputs["rows"]) != prior["rows"]
    ):
        raise ValueError("Changed cohort or inputs")
    changes = dict(prior["changes"])

    def stream():
        for k, row in inputs["rows"].items():
            src = source["rows"][k]
            path = base.PREV / src["frame"]["src"]
            off = row["origin"]
            if k in excluded or digest(path) != row["source"] or off != src["frame"]["offset"]:
                raise ValueError("Changed aerial")
            # No overwrites of a protected level, old proposal, or shared seam.
            if row["parts"] or k in changes:
                continue
            p = translate(base.polygon(row["footprint"]), *off)
            yield k, (p, cv2.imread(str(path))[:, :, ::-1].copy(), src["g"], None)

    for k, answer in infer(stream()):
        if answer:
            row = inputs["rows"][k]
            poly, ev = answer
            changes[k] = dict(
                photo=row["source"],
                outline=(np.asarray(poly.exterior.coords) - row["origin"]).tolist(),
                evidence=ev,
                review=True,
            )
            print("Photo proposal", k, ev)
    write(
        OUT / "predictions.json",
        dict(
            rows=len(inputs["rows"]),
            changes=changes,
            base=digest(PRIOR / "predictions.json"),
            model=digest(OUT / "model.json"),
            selector=digest(OUT / "selector.json"),
        ),
    )


def score():
    if read(OUT / "predictions.json")["selector"] != digest(OUT / "selector.json"):
        raise ValueError("Stale predictions")
    base.score(OUT, PRIOR)


def controls():
    base.splits()
    prev = read(PRIOR / "controls.json")
    if prev["model"] != digest(PRIOR / "model.json"):
        raise ValueError("Old results changed")
    groups = {}

    def stream():
        for group in base.GROUPS[2:]:
            groups[group] = dict(roofs=0, changes=[])
            if prev["groups"][group]["changes"]:
                raise ValueError("Expected intact controls")
            for _, row in roster(group):
                item = survey(row)
                if not item or row["reference"]["policy"] not in ("intact", "separate"):
                    continue
                p, _, rgb, g, _ = item
                yield (group, row["input"]["id"], p), (p, rgb, g, None)

    for (group, k, p), answer in infer(stream()):
        res = groups[group]
        res["roofs"] += 1
        if answer:
            poly, ev = answer
            res["changes"].append(
                dict(id=k, evidence=ev, iou=p.intersection(poly).area / p.union(poly).area)
            )
        if res["roofs"] % 500 == 0:
            print(group, res["roofs"], len(res["changes"]))
    for k, res in groups.items():
        print(k, res["roofs"], len(res["changes"]))
        if res["roofs"] != prev["groups"][k]["roofs"]:
            raise ValueError("Changed control set")
    write(
        OUT / "controls.json",
        dict(
            groups=groups, model=digest(OUT / "model.json"), selector=digest(OUT / "selector.json")
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    methods = {"predict": predict, "score": score, "controls": controls}
    p.add_argument("command", choices=methods)
    methods[p.parse_args().command]()
