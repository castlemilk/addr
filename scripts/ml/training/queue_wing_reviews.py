"""Prepare source-matched Mooroolbark training reviews outside the signed evaluation footprints."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import Polygon, box

from .. import query_scene_folds as network
from .. import roof_wing_ridges as model
from ..scene_lot_tags import frame_lonlat_bounds
from ..scene_training import atomic_json
from . import evaluate_wing_axes as bench
from . import report_wing_axes as report

ROOT = Path("data/scenes")
OUT = bench.OUT


def roster():
    with (bench.prior.OUT / "mooroolbark-addresses.csv").open() as source:
        address = {r["pfi"]: r for r in csv.DictReader(source)}
    protected = [
        box(*frame_lonlat_bounds(scene))
        for _, scene, _, _, _, _ in bench.old.human.human_cases(Path("data"))
    ]
    rows = []
    with (OUT.parent / "address-results.csv").open() as f:
        for field in csv.DictReader(f):
            r = address.get(field["vicmap_address_pfi"])
            if (
                not r
                or field["dwelling_review_scope"] != "candidate"
                or not field["current_fieldwork_url"]
            ):
                continue
            expected = field["latest_source_image_sha256"] or field["source_image_sha256"]
            if r["image"] != expected or r["scene"] != field["source_scene"]:
                continue
            scene = bench.old.read(ROOT / r["scene"] / "latest.json")
            if any(box(*frame_lonlat_bounds(scene)).intersects(p) for p in protected):
                continue
            rows.append(
                dict(
                    address=field["address"],
                    scene=r["scene"],
                    id=r["object"],
                    image=expected,
                    version=r["snapshot"],
                    fieldwork=field["current_fieldwork_url"],
                )
            )
    return rows


def analyse(r):
    args = dict(
        root=Path("data"),
        scene_id=r["scene"],
        object_id=r["id"],
        version=r["version"],
        wing_release=True,
    )
    data = network.query(**args)
    if data["sourceSha256"] != r["image"]:
        raise ValueError("Review would display a different aerial")
    graph = data["modelRetrace"]
    loc = next(
        o
        for o in bench.old.read(ROOT / r["scene"] / "latest.json")["objects"]
        if o["id"] == r["id"]
    )
    roof = Polygon(loc["ring"], loc.get("holes") or [])
    eligible = [o for o in graph["wingReview"] if o["kind"] == "valley"]
    if not eligible:
        return None
    q = eligible[0]
    return {
        **r,
        "sourceRoofRing": list(roof.exterior.coords)[:-1],
        "question": "Confirm whether two planes drain into this line. Trace the outlet to its junction, or identify the visible alternative.",
        "points": q["points"],
        "score": q["score"],
        "automaticValleys": sum(o["kind"] == "valley" for o in graph["lines"]),
        "alternativeValleys": len(eligible),
        "sceneReview": report.url(r, review=True, mode="wingridges"),
    }


def publish():
    with ProcessPoolExecutor(6, initializer=bench.development.init) as ex:
        eligible = [r for r in ex.map(analyse, roster()) if r]
    ranked = sorted(eligible, key=lambda r: (-r["score"], r["address"]))
    # Select both strong and weaker evidence so an annotation batch includes
    # hard negatives. Only one roof from each source frame receives a slot.
    picked = []
    seen = set()
    for r in [*ranked[: (len(ranked) + 1) // 2], *reversed(ranked[(len(ranked) + 1) // 2 :])]:
        if r["scene"] in seen:
            continue
        seen.add(r["scene"])
        picked.append(r)
        if len(picked) == 8:
            break
    atomic_json(
        OUT / "next-valley-reviews.json",
        dict(
            registered=bench.old.digest(model.CARD),
            eligible=len(eligible),
            scope="Prospective local training. Original Fieldwork and model photo hashes agree. Signed evaluation frames excluded. Suggestions are unadjudicated.",
            items=picked,
        ),
    )
    with (OUT / "next-valley-reviews.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "address",
                "automatic_valleys",
                "review_options",
                "suggested_from_x",
                "suggested_from_y",
                "suggested_to_x",
                "suggested_to_y",
                "source_sha256",
                "fieldwork",
                "scene_review",
            )
        )
        for r in picked:
            writer.writerow(
                (
                    r["address"],
                    r["automaticValleys"],
                    r["alternativeValleys"],
                    *r["points"][0],
                    *r["points"][1],
                    r["image"],
                    r["fieldwork"],
                    r["sceneReview"],
                )
            )
    print(
        "Prepared",
        len(picked),
        "training reviews from",
        len(eligible),
        "eligible roofs",
        flush=True,
    )


if __name__ == "__main__":
    publish()
