"""Build the offline human comparison and rank all residual errors by area."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt
from shapely.geometry import Polygon

from .predict_shadow_eaves import digest, read
from .train_attached_sections import OUT, PREVIOUS, WORK, roster


def verify(card):
    target = Polygon(card["ref"], card["refHoles"])
    for i, stage in enumerate(("before", "after")):
        shape = Polygon(card[stage], card[stage + "Holes"])
        score = 100 * target.intersection(shape).area / target.union(shape).area
        if abs(score - card["scores"][i]) > 1e-5:
            raise ValueError("Wrong drawing or score " + card["id"])
    path = OUT / card["photo"]
    if list(Image.open(path).size) != card["size"]:
        raise ValueError("Photo dimensions changed")
    return card


def locals_gallery():
    pred = read(OUT / "predictions.json")
    local = read(OUT / "local.json")
    if local["predictions"] != digest(OUT / "predictions.json") or pred["base"] != digest(
        PREVIOUS / "predictions.json"
    ):
        raise ValueError("Local forecasts changed")
    earlier = json.loads(
        (PREVIOUS / "review.js").read_text().removeprefix("const ROOFS = ").rstrip(";\n")
    )
    rows = {r["code"]: r for r in local["scores"] if r["group"] == "edited"}
    cases = []
    for card in earlier:
        key = card["id"]
        if key not in rows:
            continue
        uid = rows[key]["id"]
        before, after = [rows[key]["metrics"][k] for k in ("prior", "new")]
        card.update(
            photo="../" + card["photo"],
            before=card["after"],
            beforeHoles=card["afterHoles"],
            scores=[100 * before["iou"], 100 * after["iou"]],
            status="Unchanged",
        )
        if abs(before["iou"] - after["iou"]) > 1.0e-8:
            edit = pred["changes"][uid]
            ev = edit["evidence"]
            photo = WORK / "chips" / (uid + ".png")
            shift = np.array(ev["offset"]) - np.array(
                read(WORK / "local.json")["rows"][uid]["offset"]
            )
            if any(card[k] for k in ("beforeHoles", "refHoles")) or digest(photo) != ev["widerSha"]:
                raise ValueError("Invalid shifted frame")
            card.update(
                photo=os.path.relpath(photo, OUT),
                size=list(Image.open(photo).size),
                before=(np.array(card["before"]) + shift).tolist(),
                after=(np.array(edit["outline"]) + ev["offset"]).tolist(),
                ref=(np.array(card["ref"]) + shift).tolist(),
                addition=(np.array(ev["attached"]) + ev["offset"]).tolist(),
                seam=(np.array(ev["join"]) + ev["offset"]).tolist(),
                status="Proposed footprint",
                note="Check the connection and roof height in the wider photo.",
            )
            if key == "238":
                card.update(
                    title="Northern roof beside the driveway",
                    overview=True,
                    note="The driveway suggests a garage. The dashed line marks where the new section meets the previous outline. The building with solar panels remains separate. The aerial cannot confirm the room use or height.",
                )
        card.update(
            missing=[before["missingM2"], after["missingM2"]],
            outside=[before["excessM2"], after["excessM2"]],
        )
        cases.append(verify(card))
    if len(cases) != 56:
        raise ValueError("Missing edited cases")
    cases.sort(key=lambda c: (c["id"] != "238", -c["missing"][1] - c["outside"][1]))
    with (OUT / "review.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Case",
                "Title",
                "Prior IoU %",
                "New IoU %",
                "Prior missing m²",
                "New missing m²",
                "Prior outside m²",
                "New outside m²",
                "Review",
            ]
        )
        for c in sorted(cases, key=lambda c: -c["missing"][1] - c["outside"][1]):
            w.writerow(
                [
                    c["id"],
                    c["title"],
                    *[round(v, 2) for k in ("scores", "missing", "outside") for v in c[k]],
                    "index.html#" + c["id"],
                ]
            )
    return cases


def survey_gallery():
    first = OUT / "first"
    previous = read(first / "stress-predictions.json")["groups"]
    last = read(OUT / "stress-predictions.json")["groups"]
    changes = read(first / "stress.json")["changed"]
    sources = {
        r["input"]["id"]: r["input"]["image"] for group in previous for _, r in roster(group)
    }
    cases = []
    for item in changes:
        uid = item["uid"]
        key = uid[3:11]
        if key in {c["id"] for c in cases}:
            continue
        g = item["group"]
        j = str(item["case"])
        pick = last[g]["selected"].get(j)
        if not item["false"] and item["kind"] != "level":
            continue
        if not pick and not item["false"]:
            continue
        raw = read(WORK / (g + ".json"))["items"][int(j)]
        original = from_wkt(raw["start"])
        target = from_wkt(raw["reference"])
        wrong = previous[g]["selected"][j]
        old = Polygon(wrong["outline"]) if item["false"] else original
        new = Polygon(pick["outline"]) if pick else original
        path = Path(sources[uid]["path"])
        if digest(path) != sources[uid]["sha256"]:
            raise ValueError("Changed survey image")

        def metrics(p, reference=target):
            return 100 * p.intersection(reference).area / p.union(reference).area

        error = last[g].get("deferred", {}).get(j, {}).get("deferred")
        note = (
            "This starts with a higher surface. The survey also contains a connected lower section."
        )
        if item["false"]:
            note = (
                "The original crop leaves too little space to check the outside edge. A wider photo is needed."
                if error == "widen imagery"
                else "The existing seam has stronger support than one of the new sides. Keep the current edge for review."
            )
        if item["kind"] == "masked":
            note += " A simulated omission elsewhere on this building remains."
        cases.append(
            verify(
                dict(
                    id=key,
                    photo=os.path.relpath(path, OUT),
                    size=list(Image.open(path).size),
                    title="Rejected extension" if item["false"] else "Connected lower section",
                    status="Survey backtest",
                    originalTrial=item["false"],
                    note=note,
                    before=list(old.exterior.coords),
                    after=list(new.exterior.coords),
                    ref=list(target.exterior.coords),
                    beforeHoles=[],
                    afterHoles=[],
                    refHoles=[],
                    scores=[metrics(old), metrics(new)],
                )
            )
        )
    return cases


if __name__ == "__main__":
    gallery = locals_gallery() + survey_gallery()
    (OUT / "review.js").write_text(
        "const ROOFS = " + json.dumps(gallery, separators=(",", ":")) + ";\n"
    )
    print(len(gallery), "comparisons")
