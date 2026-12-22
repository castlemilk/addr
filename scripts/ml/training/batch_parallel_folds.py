"""Replay the published suburb portfolio and record every removed line against its original."""

import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import cv2
from shapely.geometry import Polygon

from .. import roof_parallel_folds as model
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from .batch_valley_network import inventory, link
from .evaluate_parallel_folds import inspect_edits, release
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import BASE, REPORT, compact, compressed, saved


def pair_counts(layer, g):
    rows = layer["lines"]
    return Counter(
        "/".join(sorted((rows[i]["kind"], rows[j]["kind"]))) for i, j, _ in model.bands(layer, g)
    )


def scene_batch(items):
    cv2.setNumThreads(1)
    directory = Path("data/scenes") / items[0]["scene"]
    snapshot = read(directory / "latest.json")
    photo = scenes.read_source(directory, snapshot)
    g = scenes.grid(snapshot)[1]
    buildings = {r["id"]: r for r in snapshot["objects"] if r["kind"] == "building"}
    card, weights = release()
    results = []
    for r in items:
        if (r["photo"], r["signature"], r["gsd"], r["status"]) != (
            snapshot["image_sha256"],
            snapshot["model_signature"],
            g,
            "drawn",
        ):
            raise ValueError(f"Photo or source drawing changed at {r['address']}")
        obj = buildings[r["object"]]
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        before = {**compact(r["automatic"]), "reviewCrests": compact(r["review"])}
        after = model.refine(photo, roof, g, before, card, weights)
        entry = {
            k: r[k] for k in ("pfi", "mapped", "address", "scene", "object", "photo", "signature")
        }
        for t, new in layers(after).items():
            old = layers(before)[t]
            inspect_edits(old, new)
            entry[t] = dict(
                beforeLines=len(old["lines"]),
                afterLines=len(new["lines"]),
                beforeValleys=sum(line["kind"] == "valley" for line in old["lines"]),
                afterValleys=sum(line["kind"] == "valley" for line in new["lines"]),
                beforePairs=pair_counts(old, g),
                afterPairs=pair_counts(new, g),
                decisions=new["parallelResolutions"],
                pending=new["parallelChecks"],
            )
        results.append(entry)
    return results


def main(workers):
    sha = digest(model.REGISTRATION)
    old = read(BASE / "mooroolbark.json")
    archive = BASE / "mooroolbark-drawings.json.gz"
    if old["registration"] != digest(model.parent.REGISTRATION) or old["drawingsSha256"] != digest(
        archive
    ):
        raise ValueError("The frozen suburb drawing changed")
    rows = saved(archive)["items"]
    keys = ("pfi", "mapped", "address", "scene", "object", "photo", "signature")
    if sorted(tuple(r[k] for k in keys) for r in rows) != sorted(
        tuple(r[k] for k in keys) for r in inventory()
    ):
        raise ValueError("Addresses or mapped roofs changed")
    groups = [
        list(v)
        for _, v in groupby(sorted(rows, key=lambda r: r["scene"]), key=lambda r: r["scene"])
    ]
    with ProcessPoolExecutor(workers) as pool:
        results = [r for rs in pool.map(scene_batch, groups) for r in rs]
    if len(rows) != len(results) or sha != digest(model.REGISTRATION):
        raise ValueError("Missing roofs or the release changed during replay")
    totals = dict(
        registration=sha,
        baselineDrawingsSha256=digest(archive),
        roofs=len(results),
        aerials=len(groups),
    )
    for t in ("automatic", "review"):
        data = [r[t] for r in results]
        drops = [d for row in data for d in row["decisions"]]
        pairs = {
            side: sum((Counter(x[side + "Pairs"]) for x in data), Counter())
            for side in ("before", "after")
        }
        totals[t] = dict(
            closePairs={k: sum(v.values()) for k, v in pairs.items()},
            closePairsByKind=pairs,
            changedRoofs=sum(bool(x["decisions"]) for x in data),
            withdrawn=len(drops),
            byKind=Counter(x["withdrawnKind"] for x in drops),
            byEvidence=Counter(x["evidence"] for x in drops),
            pending=sum(len(x["pending"]) for x in data),
            roofsWithValleys={
                side: sum(x[side + "Valleys"] > 0 for x in data) for side in ("before", "after")
            },
        )
    ledger = REPORT / "mooroolbark-changes.json.gz"
    compressed(ledger, dict(**totals, items=results))
    totals["ledger"] = digest(ledger)
    path = REPORT / "mooroolbark-addresses.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "address",
                "pfi",
                "automatic_close_pairs_before",
                "automatic_close_pairs_after",
                "review_close_pairs_before",
                "review_close_pairs_after",
                "review_withdrawn",
                "review_needs_check",
                "drawing",
            ]
        )
        for row in sorted(results, key=lambda r: r["address"]):
            w.writerow(
                [
                    row["address"],
                    row["pfi"],
                    *[
                        sum(row[t][side + "Pairs"].values())
                        for t in ("automatic", "review")
                        for side in ("before", "after")
                    ],
                    len(row["review"]["decisions"]),
                    len(row["review"]["pending"]),
                    link(row["scene"], row["object"], model="distinct"),
                ]
            )
    os.replace(tmp, path)
    atomic_json(REPORT / "mooroolbark.json", totals)
    print(totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    main(p.parse_args().workers)
