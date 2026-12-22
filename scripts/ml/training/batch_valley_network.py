"""Draw valleys across the complete, singly addressed Mooroolbark roofs in the local register."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from urllib.parse import urlencode

import cv2
from shapely.geometry import Polygon

from .. import scene_roof_network
from .. import valley_span_agreement as model
from ..mooroolbark_register import BASE
from ..scene_training import atomic_json
from .evaluate_valley_network import layers, old_axes, predict_pair
from .fit_valley_network import REPORT, WORK
from .prepare_direct_valleys import digest


def link(scene, obj, review=True, *, status="all", model="continuity"):
    params = dict(
        scene=scene,
        object=obj,
        layer="model",
        valleys=model,
        frame="all",
        lots="all",
        status=status,
    )
    if review:
        params["crestReview"] = "1"
    return "http://127.0.0.1:3008/scenes?" + urlencode(params)


def inventory():
    with sqlite3.connect((BASE / "current.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in db.execute("""
            WITH single AS (SELECT aerial_id FROM coverage WHERE active AND numbered AND aerial_id IS NOT NULL
                            GROUP BY aerial_id HAVING COUNT(*)=1)
            SELECT c.pfi,c.title AS address,c.mapped_id AS mapped,a.scene,a.object_id AS object,
                   i.image_sha AS photo,i.signature,c.iou AS mapAgreement
            FROM coverage c JOIN single USING (aerial_id) JOIN aerial a ON a.id=c.aerial_id
            JOIN imagery i ON i.scene=a.scene
            WHERE c.active AND c.numbered AND c.inside_boundary AND c.address_result='both_sources'
                  AND c.iou>=0.70 AND c.pin_count=1 AND a.complete
            ORDER BY a.scene,c.pfi""")
        ]
    if not rows or any(
        len({r[key] if key != "object" else (r["scene"], r[key]) for r in rows}) != len(rows)
        for key in ("mapped", "pfi", "object")
    ):
        raise ValueError("Incomplete or ambiguous batch identity")
    return rows


def chunk(job):
    cv2.setNumThreads(1)
    registration, rows = job
    scene = rows[0]["scene"]
    root = Path("data/scenes") / scene
    latest = json.loads((root / "latest.json").read_bytes())
    if any(
        (r["photo"], r["signature"]) != (latest["image_sha256"], latest["model_signature"])
        for r in rows
    ):
        raise ValueError(f"Register and current photo or model disagree on {scene}")
    photo = scene_roof_network.read_source(root, latest)
    # Bind cached drawings to the precise input bytes, implementation and selection.
    ident = hashlib.sha256(
        json.dumps(
            [registration, digest(__file__), digest(root / "latest.json"), rows], sort_keys=True
        ).encode()
    ).hexdigest()
    cached = WORK / "batch" / (ident + ".json")
    if cached.is_file():
        return json.loads(cached.read_bytes())
    objects = {o["id"]: o for o in latest["objects"] if o["kind"] == "building"}
    g = scene_roof_network.grid(latest)[1]
    output = []
    for current in rows:
        o = objects[current["object"]]
        roof = Polygon(o["ring"], o.get("holes") or [])
        if not roof.is_valid or roof.is_empty:
            # Record the actual abstention. No model output can diagnose a valley on an invalid eave.
            output.append(dict(**current, status="outline needs repair"))
            continue
        previous, new = predict_pair(photo, roof, g)
        item = dict(**current, status="drawn", gsd=g)
        for tier, layer in layers(new).items():
            old = layers(previous)[tier]
            previous_axes = old_axes(old, layer)
            item[tier] = dict(
                lines=layer["lines"],
                apexes=layer["apexes"],
                previousValleys=sum(r["kind"] == "valley" for r in old["lines"]),
                previousValleyAxes=previous_axes,
            )
        output.append(item)
    if registration != digest(model.REGISTRATION):
        raise ValueError("Valley registration changed during batch")
    atomic_json(cached, output)
    return output


def counts(rows, tier):
    out = Counter()
    for row in rows:
        if row["status"] != "drawn":
            continue
        d = row[tier]
        now = sum(r["kind"] == "valley" for r in d["lines"])
        old = d["previousValleys"]
        out.update(
            dict(
                previousLines=old,
                lines=now,
                previousRoofs=int(old > 0),
                roofs=int(now > 0),
                moreValleys=int(now > old),
                firstValley=int(now > 0 and not old),
            )
        )
    return dict(out)


def save(rows, registration):
    REPORT.mkdir(parents=True, exist_ok=True)
    state = dict(Counter(r["status"] for r in rows))
    summary = dict(
        registration=registration,
        roofs=len(rows),
        scenes=len({r["scene"] for r in rows}),
        states=state,
        automatic=counts(rows, "automatic"),
        review=counts(rows, "review"),
    )
    target = REPORT / "mooroolbark-drawings.json.gz"
    payload = json.dumps(
        dict(**summary, coordinates="Full native aerial pixels, origin at top left", items=rows),
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
    os.replace(tmp, target)
    summary["drawingsSha256"] = digest(target)
    csvfile = REPORT / "mooroolbark-addresses.csv"
    with csvfile.with_suffix(".tmp").open("w", newline="") as f:
        names = [
            "address",
            "pfi",
            "status",
            "automatic_v12_1",
            "automatic_v13",
            "review_v12_1",
            "review_v13",
            "open_drawing",
        ]
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for item in sorted(rows, key=lambda v: v["address"]):
            record = {k: item[k] for k in ("address", "pfi", "status")}
            for tier in ("automatic", "review"):
                if item["status"] == "drawn":
                    record[tier + "_v12_1"] = item[tier]["previousValleys"]
                    record[tier + "_v13"] = sum(r["kind"] == "valley" for r in item[tier]["lines"])
            writer.writerow(dict(**record, open_drawing=link(item["scene"], item["object"])))
    os.replace(csvfile.with_suffix(".tmp"), csvfile)
    atomic_json(REPORT / "mooroolbark.json", summary)
    print(summary, flush=True)


def main(workers):
    registration = digest(model.REGISTRATION)
    rows = inventory()
    jobs = [(registration, list(group)) for _, group in groupby(rows, key=lambda r: r["scene"])]
    (WORK / "batch").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        result = []
        for i, part in enumerate(pool.map(chunk, jobs), 1):
            result.extend(part)
            if i % 25 == 0:
                print(i, "of", len(jobs), "aerials", len(result), "roofs", flush=True)
    if len(result) != len(rows) or registration != digest(model.REGISTRATION):
        raise ValueError("Batch coverage or model changed")
    save(result, registration)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    main(p.parse_args().workers)
