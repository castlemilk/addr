"""Freeze step forecasts for each previously scored roof before opening edits."""

import argparse
from itertools import islice

import cv2
import numpy as np
from shapely.affinity import translate

from ..roof_step_chain import exposed_sides, predict_batch
from . import replay_corner_completion as base
from .train_step_chain import OUT, PREVIOUS, digest, read, roster, survey, weights, write
from .train_wing_edges import weights as wing_head


def infer(stream):
    import torch

    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net = weights()
    if not net.limits:
        raise ValueError("Run train_step_chain calibrate before inference")
    if torch.backends.mps.is_available():
        net.to("mps")
    head = wing_head()[0]
    while batch := list(islice(stream, 24)):
        keys, rows = zip(*batch, strict=True)
        yield from zip(keys, predict_batch(rows, net, head), strict=True)


def predict():
    ids = base.splits()
    inputs = read(base.ASSOCIATION / "predictions.json")
    source = read(base.PREV / "predictions.json")
    prior = read(PREVIOUS / "predictions.json")
    contacts = read(OUT / "contacts.json")
    if (
        prior["model"] != digest(PREVIOUS / "model.json")
        or prior["base"] != digest(PREVIOUS.parent / "predictions.json")
        or contacts["earlier"] != digest(base.ASSOCIATION / "predictions.json")
        or inputs["source"] != digest(base.PREV / "predictions.json")
        or inputs["rows"].keys() != source["rows"].keys()
        or len(inputs["rows"]) != prior["rows"]
    ):
        raise ValueError("Changed cohort or predictions")
    changes = dict(prior["changes"])

    def inputs_for_review():
        for k, row in inputs["rows"].items():
            src = source["rows"][k]
            path = base.PREV / src["frame"]["src"]
            off = row["origin"]
            if k in ids or digest(path) != row["source"] or src["frame"]["offset"] != off:
                raise ValueError("Invalid source")
            old = prior["changes"].get(k, {})
            if row["parts"] or old.get("patches"):
                continue
            previous = base.forecast(base.polygon(row["footprint"]), old)["projected"]
            p = translate(previous, *off)
            rgb = cv2.imread(str(path))[:, :, ::-1].copy()
            shared = [other["shared"] for other in contacts["rows"].get(k, [])]
            yield k, (p, rgb, src["g"], shared, None)

    for k, answer in infer(inputs_for_review()):
        if not answer:
            continue
        shape, reason = answer
        row = inputs["rows"][k]
        changes[k] = dict(
            photo=row["source"],
            outline=(np.asarray(shape.exterior.coords) - row["origin"]).tolist(),
            evidence=reason,
            review=True,
        )
        if reason["route"] == "tree return":
            src = source["rows"][k]
            path = base.PREV / src["frame"]["src"]
            option = exposed_sides(shape, cv2.imread(str(path))[:, :, ::-1].copy(), src["g"])
            if option:
                changes[k]["registration"] = option
        print(k, reason)
    write(
        OUT / "predictions.json",
        dict(
            rows=len(inputs["rows"]),
            changes=changes,
            base=digest(PREVIOUS / "predictions.json"),
            model=digest(OUT / "model.json"),
            contacts=digest(OUT / "contacts.json"),
        ),
    )


def score():
    if read(OUT / "predictions.json")["contacts"] != digest(OUT / "contacts.json"):
        raise ValueError("Contact hints changed")
    base.score(OUT, PREVIOUS)


def controls():
    base.splits()
    prior = read(PREVIOUS / "controls.json")
    data = {}

    def stream():
        for group in base.GROUPS[2:]:
            data[group] = dict(roofs=0, changes=[])
            if prior["groups"][group]["changes"]:
                raise ValueError("Expected intact wing forecasts")
            for _, row in roster(group):
                info = survey(row)
                if not info or row["reference"]["policy"] not in ("intact", "separate"):
                    continue
                p, _, rgb, g, _ = info
                yield (group, row["input"]["id"], p), (p, rgb, g, (), None)

    for (group, k, p), answer in infer(stream()):
        data[group]["roofs"] += 1
        if answer:
            shape, reason = answer
            data[group]["changes"].append(
                dict(id=k, evidence=reason, iou=p.intersection(shape).area / p.union(shape).area)
            )
        if data[group]["roofs"] % 500 == 0:
            print(group, data[group]["roofs"], len(data[group]["changes"]))
    for key, group in data.items():
        print(key, group["roofs"], len(group["changes"]))
        if group["roofs"] != prior["groups"][key]["roofs"]:
            raise ValueError("Survey split changed")
    write(OUT / "controls.json", dict(groups=data, model=digest(OUT / "model.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {"predict": predict, "score": score, "controls": controls}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
