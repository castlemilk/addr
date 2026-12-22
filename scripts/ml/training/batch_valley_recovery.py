"""Redraw the 4,204 source-bound Mooroolbark roofs and preserve their v13 comparison."""

import argparse
import csv
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import cv2
from shapely.geometry import Polygon

from .. import roof_valley_recovery as model
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from .batch_valley_network import counts, inventory, link
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_valley_network import REPORT as V13
from .fit_valley_recovery import REPORT
from .prepare_direct_valleys import digest


def url(scene, obj, *, status="all", review=True):
    return link(scene, obj, review, status=status, model="recovery")


def drawn(rows):
    return sum(r["kind"] == "valley" for r in rows)


def scene_batch(items):
    cv2.setNumThreads(1)
    scene = items[0]["scene"]
    root = Path("data/scenes") / scene
    snapshot = read(root / "latest.json")
    photo = scenes.read_source(root, snapshot)
    objects = {r["id"]: r for r in snapshot["objects"]}
    g = scenes.grid(snapshot)[1]
    card, weights = model.registered(
        model.REGISTRATION.read_bytes(), model.prior.REGISTRATION.read_bytes()
    )
    result = []
    for r in items:
        if (
            r["photo"] != snapshot["image_sha256"]
            or r["signature"] != snapshot["model_signature"]
            or g != r["gsd"]
        ):
            raise ValueError(f"Stale input at {r['address']}")
        b = objects[r["object"]]
        roof = Polygon(b["ring"], b.get("holes") or [])
        if b["kind"] != "building" or not roof.is_valid or r["status"] != "drawn":
            raise ValueError("Earlier drawing cannot be replayed")
        before = dict(
            lines=r["automatic"]["lines"],
            apexes=r["automatic"]["apexes"],
            status="predicted",
            reviewCrests=dict(lines=r["review"]["lines"], apexes=r["review"]["apexes"]),
        )
        after = model.refine(photo, roof, g, before, card, weights)
        output = {k: v for k, v in r.items() if k not in ("automatic", "review")}
        for t, new in layers(after).items():
            old = layers(before)[t]
            if old["apexes"] != new["apexes"] or [
                line for line in old["lines"] if line["kind"] != "valley"
            ] != [line for line in new["lines"] if line["kind"] != "valley"]:
                raise ValueError("Existing crest differs")
            output[t] = dict(
                lines=new["lines"],
                apexes=new["apexes"],
                withdrawn=new["withdrawnValleys"],
                added=sum(
                    line.get("source") in {"roofValleyRecovery", "pairedRidgeReturns"}
                    for line in new["lines"]
                ),
                previousValleys=drawn(old["lines"]),
            )
        result.append(output)
    return result


def main(workers):
    sha = digest(model.REGISTRATION)
    old = read(V13 / "mooroolbark.json")
    archived = V13 / "mooroolbark-drawings.json.gz"
    if old["registration"] != digest(model.prior.REGISTRATION) or old["drawingsSha256"] != digest(
        archived
    ):
        raise ValueError("V13 drawings changed")
    with gzip.open(archived, "rt") as f:
        rows = json.load(f)["items"]
    keys = ("pfi", "mapped", "scene", "object", "signature", "photo", "address")
    if {tuple(r[k] for k in keys) for r in rows} != {
        tuple(r[k] for k in keys) for r in inventory()
    }:
        raise ValueError("Address-to-roof register changed")
    result = []
    groups = [
        list(v)
        for _, v in groupby(sorted(rows, key=lambda r: r["scene"]), key=lambda r: r["scene"])
    ]
    with ProcessPoolExecutor(workers) as pool:
        for i, portion in enumerate(pool.map(scene_batch, groups), 1):
            result.extend(portion)
            if i % 40 == 0:
                print(i, "aerials", len(result), "roofs", flush=True)
    if len(result) != len(rows) or sha != digest(model.REGISTRATION):
        raise ValueError("Incomplete run or changed model")
    summary = dict(
        registration=sha,
        baselineDrawingsSha256=old["drawingsSha256"],
        roofs=len(rows),
        scenes=len(groups),
    )
    for tier in ("automatic", "review"):
        summary[tier] = {
            **counts(result, tier),
            "added": sum(r[tier]["added"] for r in result),
            "withdrawn": sum(len(r[tier]["withdrawn"]) for r in result),
            "lostLastValley": sum(
                bool(r[tier]["previousValleys"]) and not drawn(r[tier]["lines"]) for r in result
            ),
            "changedRoofs": sum(bool(r[tier]["withdrawn"] or r[tier]["added"]) for r in result),
        }
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "mooroolbark-drawings.json.gz"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(
                dict(**summary, coordinates="Native aerial pixels", items=result),
                separators=(",", ":"),
                allow_nan=False,
            ).encode(),
            compresslevel=6,
            mtime=0,
        )
    )
    os.replace(tmp, path)
    summary["drawingsSha256"] = digest(path)
    path = REPORT / "mooroolbark-addresses.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "address",
                "pfi",
                "automatic_v13",
                "automatic_v14",
                "review_v13",
                "review_v14",
                "review_added",
                "review_withdrawn",
                "open_drawing",
            ]
        )
        for r in sorted(result, key=lambda r: r["address"]):
            w.writerow(
                [
                    r["address"],
                    r["pfi"],
                    r["automatic"]["previousValleys"],
                    drawn(r["automatic"]["lines"]),
                    r["review"]["previousValleys"],
                    drawn(r["review"]["lines"]),
                    r["review"]["added"],
                    len(r["review"]["withdrawn"]),
                    url(r["scene"], r["object"]),
                ]
            )
    os.replace(tmp, path)
    atomic_json(REPORT / "mooroolbark.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    main(p.parse_args().workers)
