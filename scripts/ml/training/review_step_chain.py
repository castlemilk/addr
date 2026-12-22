"""Produce a local-only photo browser. All overlays use the scored frame."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt
from shapely.geometry import Polygon

from .train_step_chain import OUT, WORK, digest, read


def wide(points, r):
    return (np.asarray(points) + r["offset"]).tolist() if points else []


def local(data, changes):
    info = read(OUT / "contacts.json")["rows"]
    cases = {r["code"]: r for r in data["cases"]}
    for code in dict.fromkeys(
        ["230", "241", "227"] + [k for k, r in cases.items() if changes[r["id"]].get("review")]
    ):
        r = cases[code]
        parts = r["rings"]
        old, new = wide(parts["prior"], r), wide(parts["new"], r)
        with Image.open(OUT / r["src"]) as im:
            size = im.size
        marks = r["metrics"]
        row = dict(
            id=code,
            title=r["title"],
            photo=r["src"],
            size=size,
            before=old,
            after=new,
            scores=[100 * marks[name]["iou"] for name in ("prior", "new")],
            ref=wide(r["ref"], r),
            dashed=[],
            status="Photo proposal · review",
            target=wide(r["target"], r),
            survey=False,
        )
        if code == "227":
            row.update(
                title="Lower cover retained",
                status="Protected · unchanged",
                alternative=wide(parts["reviewAfter"], r),
                note="Both roof levels are unchanged. The separate upper option scores 87.34%. Tree cover still hides its join.",
            )
        else:
            ev = changes[r["id"]]["evidence"]
            if ev["route"] == "tree return":
                row.update(
                    title="Short return beside the canopy",
                    dashed=[0],
                    note=f"The white trim turns {ev['riseM']:.2f} m where it emerges from the tree. The dashed section follows the two visible ends. The saved edit crosses the tree in a straighter line.",
                )
            elif ev["route"] == "contact":
                other = info[r["id"]][0]
                row.update(
                    title="26 Reay Road and 1 Mills Place",
                    status="Adjoining roofs · review",
                    contact=other["shared"],
                    note=f"The earlier line cuts across a bright roof fixture. The nearer of two parallel edges runs {ev['runM']:.2f} m along the join, about {ev['moveM']:.2f} m beyond that line. The register places 1 Mills Place on the lighter roof below. The exact dividing line still needs review.",
                )
            else:
                row["note"] = (
                    "The model proposes a series of straight runs and returns. Check both exposed ends before accepting any change."
                )
        option = changes[r["id"]].get("registration")
        if option:
            ring = option["wideRing"]
            photo = Polygon(ring)
            truth = Polygon(row["ref"])
            row.update(
                aligned=ring,
                alignmentScore=100 * photo.intersection(truth).area / photo.union(truth).area,
            )
        yield row


def survey_rows(challenge):
    saved = read(WORK / "baseline.json")
    if saved["earlier"] != challenge["earlier"]:
        raise ValueError("Wrong benchmark")
    for old, r in zip(saved["rows"], challenge["trials"], strict=True):
        if r["kind"] != "stairs":
            continue
        if (old["id"], old["vertex"]) != (r["id"], r["vertex"]):
            raise ValueError("Wrong case")
        path = Path(old["image"]["path"])
        before = list(from_wkt(old["old"]).exterior.coords)
        ref = list(from_wkt(old["reference"]).exterior.coords)
        code = r["id"][3:11] + "-" + str(r["vertex"])
        with Image.open(path) as im:
            size = im.size
        state = "Recovered" if r["after"]["hit"] else "Missed"
        method = (r["evidence"] or {}).get("route", "")
        note = {
            "profile": "The model fits stepped eaves to the aerial and checks for supporting straight edges.",
            "repeating": "The model continues repeated bays only when the aerial supports their direction.",
            "": "No new fit passed. The earlier outline is retained.",
        }[method]
        if abs(r["before"]["iou"] - r["checked"]["before"]["iou"]) > 0.0001:
            note += f" The archive overstated the starting overlap. Rechecking both sides on a 0.1 mm grid gives {100 * r['checked']['before']['iou']:.2f}% before and {100 * r['checked']['after']['iou']:.2f}% after."
        if r["after"]["false"]:
            note += " The addition fails the 65% precision check."
        if not r["after"]["hit"]:
            note += " The outline still misses the recovery threshold."
        yield dict(
            id=code,
            title="Surveyed steps",
            photo=os.path.relpath(path, OUT),
            size=size,
            before=before,
            after=r["outline"] or before,
            scores=[100 * r[name]["iou"] for name in ("before", "after")],
            ref=ref,
            note=note,
            review=note,
            survey=True,
            status=state + " · simulated cut",
            target=[],
            dashed=[],
        )


def build():
    data = read(OUT / "local.json")
    if data["predictions"] != digest(OUT / "predictions.json"):
        raise ValueError("Predictions changed")
    changes = read(OUT / "predictions.json")["changes"]
    out = list(local(data, changes))
    test = read(OUT / "challenge.json")
    if test["source"] != digest(OUT / "model.json"):
        raise ValueError("Model changed")
    out.extend(survey_rows(test))
    for row in out:
        ref = Polygon(row["ref"])
        for points, score in zip(("before", "after"), row["scores"], strict=True):
            p = Polygon(row[points])
            if abs(p.intersection(ref).area / p.union(ref).area * 100 - score) > 0.001:
                raise ValueError(row["id"])
    (OUT / "review.js").write_text(
        "const ROOFS = " + json.dumps(out, separators=(",", ":")) + ";\n"
    )


if __name__ == "__main__":
    build()
