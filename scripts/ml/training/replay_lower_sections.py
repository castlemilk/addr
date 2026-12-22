"""Freeze the proposals first. Read human edits and survey labels only in the judge."""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt
from shapely.affinity import translate

from .. import roof_lower_guard as guard
from .calibrate_lower_sections import engine, weights
from .collect_attached_sections import bindings
from .collect_lower_sections import (
    GROUPS,
    OUT,
    PREVIOUS,
    SOURCE,
    WORK,
    digest,
    load,
    read,
    split_check,
    write,
)
from .lower_section_neighbours import exclusions
from .predict_shadow_eaves import image
from .replay_eave_continuity import last


def casefile(group, model, initial):
    photos = read(WORK / (group + "-images.json"))["photos"]
    rows, x = load(group)
    prior = read(PREVIOUS / "stress-predictions.json")["groups"][group]
    if prior["source"] != digest(SOURCE / (group + ".json")):
        raise ValueError("Trial source changed")
    old = read(SOURCE / (group + ".json"))["items"]
    neighbours = exclusions(group)
    scores = engine.rank(x, model)
    out = {}
    i = 0
    for r in rows:
        k = r["key"]
        rec = old[int(k)]
        if rec["uid"] != r["uid"] or rec["g"] != 0.125:
            raise ValueError("Changed survey frame")
        z = scores[i : i + r["count"]]
        i += len(z)
        if k in prior["selected"]:
            out[k] = {"retain": True}
            continue
        if not len(z):
            continue
        forecast = {}
        shape = from_wkt(rec["start"])
        for name, other in (("mapped", neighbours[r["uid"]]), ("aerial", None)):
            args = shape, r["edges"], r["q"], z, rec["g"], model
            if initial:
                pick = engine.decide(*args, neighbours=other)
            else:
                pick = guard.reviewed(
                    *args,
                    x[i - len(z) : i],
                    lambda uid=r["uid"]: np.asarray(image(dict(id=uid, image=photos[uid]))),
                    neighbours=other,
                )
            if pick:
                forecast[name] = pick
        if forecast:
            out[k] = forecast
    if i != len(scores):
        raise ValueError("Misaligned features")
    return dict(
        proposals=out,
        source=prior["source"],
        candidates=digest(WORK / (group + ".json")),
        exclusions=digest(WORK / (group + "-exclusions.json")),
    )


def local_images():
    base = last.base
    local = read(SOURCE / "local.json")
    inputs = read(base.ASSOCIATION / "predictions.json")["rows"]
    frames = read(base.PREV / "predictions.json")["rows"]
    if (
        local["inputs"] != bindings()
        or local["rows"].keys() != inputs.keys()
        or inputs.keys() != frames.keys()
    ):
        raise ValueError("Changed local inputs")
    changes = read(PREVIOUS / "predictions.json")["changes"]
    # All known independent local roofs in the same Vicmap pixel frame.
    origins = {
        k: np.array(v["frame"]["bounds"][:2]) + v["frame"]["offset"] for k, v in frames.items()
    }
    for uid, meta in local["rows"].items():
        row = inputs[uid]
        if meta.get("skip") or uid in changes or row["parts"] or row["footprint"]["holes"]:
            continue
        frame = frames[uid]["frame"]
        path = SOURCE / "chips" / (uid + ".png") if meta["pad"] else base.PREV / frame["src"]
        if (
            digest(path) != meta["photo"]
            or frame["offset"] != meta["offset"]
            or meta["source"] != row["source"]
        ):
            raise ValueError("Different local image")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        off = np.array(meta["offset"]) + meta["pad"]
        p = translate(base.polygon(row["footprint"]), *off)
        peers = []
        for k, a in origins.items():
            delta = a - origins[uid] + off
            if k != uid and np.max(np.abs(delta)) < 2 * max(rgb.shape):
                peers.append(translate(base.polygon(inputs[k]["footprint"]), *delta))
        yield uid, row, p, off, rgb, frames[uid]["g"], peers


def local_predict(model, initial, output):
    old = read(PREVIOUS / "predictions.json")
    changes = old["changes"].copy()
    checks = {}
    for uid, row, p, off, rgb, g, peers in local_images():
        # The local inventory is incomplete. Apply the stricter aerial cut even with peers.
        if initial:
            pick = engine.propose(p, rgb, g, dict(model, mapped=model["aerial"]), neighbours=peers)
        else:
            pick = guard.propose(p, rgb, g, model, neighbours=peers, incomplete=True)
        checks[uid] = dict(peers=len(peers), selected=bool(pick and "outline" in pick))
        if not pick:
            continue
        if pick.get("deferred"):
            checks[uid]["reason"] = pick["deferred"]
            continue
        part = (np.asarray(pick["part"]) - off).tolist()
        evidence = dict(
            score=pick["score"],
            level="unverified",
            attached=part,
            join=[part[0], part[-2]],
            offset=off.tolist(),
        )
        changes[uid] = dict(
            outline=(np.asarray(pick["outline"]) - off).tolist(),
            evidence=evidence,
            review=True,
            photo=row["source"],
        )
    print("local", len(checks), "eligible", len(changes) - len(old["changes"]), "new")
    write(
        output / "predictions.json",
        dict(
            rows=old["rows"],
            changes=changes,
            checks=checks,
            base=model["parent"],
            model=digest(OUT / "model.json"),
            source=digest(SOURCE / "local.json"),
            guard=digest(Path(guard.__file__)),
            code=digest(Path(__file__)),
        ),
    )


def predict(initial=False):
    output = OUT / "first" if initial else OUT
    if initial:
        (OUT / "first").mkdir(exist_ok=True)
        shutil.copyfile(OUT / "model.json", OUT / "first/model.json")
    cv2.setNumThreads(1)
    model = weights()
    if split_check() != model["splits"]:
        raise ValueError("Cohort drift")
    groups = {g: casefile(g, model, initial) for g in GROUPS[2:]}
    local_predict(model, initial, output)
    write(
        output / "stress-predictions.json",
        dict(groups=groups, local=digest(output / "predictions.json"), previous=model["challenge"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", action="store_true")
    predict(parser.parse_args().first)
