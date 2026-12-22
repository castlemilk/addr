"""A local gallery of scored predictions. These notes never enter training."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt
from shapely.geometry import Polygon

from .replay_turn_selection import targets
from .train_turn_selection import OUT, PREV, digest, read

NOTES = {
    "C002DF9C-2": (
        "White wing beside the red roof",
        "The white wing reaches its outer edge. The short step beside the red roof follows the ends of the visible eaves. Branches obscure the opposite side.",
    ),
    "C8BAE01B-3": (
        "Side wall and upper corner",
        "The long wall continues to the top corner. Two sloping roof lines help place the smaller step. The dark recess stays outside.",
    ),
    "2EDEFF3A-10": (
        "Two shallow steps",
        "Three straight sections of bright trim establish the two short turns along the upper left edge.",
    ),
    "4A18F7C0-3": (
        "Paired turns by the drive",
        "The lower corner now follows the turn by the driveway. The competing fit on the other side was left out.",
    ),
    "E83AD6BA-1": (
        "Terrace beside the garden",
        "The outline follows the surveyed terrace. The aerial cannot confirm the roof extent beneath the lawn. This is the closest result to the 65% threshold.",
    ),
    "62F41BEE-4": (
        "Rear step by the trees",
        "The recess on the left stays outside the outline. The smallest remaining error is hard to resolve next to the overhanging tree.",
    ),
    "9222F64F-9": (
        "Short offsets in the trim",
        "The earlier straight edge crossed two small steps in the trim. The ends of three measured runs now locate both turns.",
    ),
}


def render(x, parent, old, r):
    src = Path(x["image"]["path"])
    if digest(src) != x["image"]["sha256"]:
        raise ValueError("Changed source")
    with Image.open(src) as im:
        size = im.size
    shifted = "direction" in r
    code = x["id"][3:11] + "-" + str(x["vertex"])
    before = (
        r["start"]
        if shifted
        else old["outline"] or parent["outline"] or list(from_wkt(x["old"]).exterior.coords)
    )
    after = r["outline"] or before
    ref = from_wkt(x["reference"])
    scores = [100 * r[k]["iou"] for k in ["before", "after"]]
    for pts, s in zip([before, after], scores, strict=True):
        shape = Polygon(pts)
        if abs(shape.intersection(ref).area / shape.union(ref).area * 100 - s) > 0.01:
            raise ValueError("Drawing and score disagree " + code)
    proposal = old.get("diagnosis", {}) if not shifted else {}
    if shifted:
        code += "-shift" + r["index"]
        title, note = (
            "Shifted starting line",
            "Both ends of the straight starting edge moved slightly. The original aerial stayed fixed.",
        )
    else:
        title, note = NOTES.get(code, ("Stepped eaves", "The previous outline is retained."))
    status = "Recovered" if r["after"]["hit"] else "Missed"
    if r["evidence"]:
        corners = r["corners"]
        note += f" Recovered {r['after']['share']:.1%} of the missing area."
        if corners["lost"]:
            note += f" A previously covered corner is now {corners['furthestM']:.2f} m outside the outline."
            status = "Check corner"
        else:
            note += f" All {corners['coveredBefore']} previously covered corners remain within {corners['toleranceM']:.2f} m of the footprint."
    elif r["after"]["hit"]:
        status = "Retained"
    else:
        note += " The model still misses the surveyed step."
    return dict(
        id=code,
        title=title,
        note=note,
        status=status + (" · alignment test" if shifted else " · simulated cut"),
        photo=os.path.relpath(src, OUT),
        size=size,
        ref=list(ref.exterior.coords),
        before=before,
        after=after,
        scores=scores,
        proposal=proposal.get("hypothesis"),
        oldScore=100 * proposal.get("forced", {}).get("iou", 0),
    )


def protected():
    local = read(OUT / "local.json")
    if local["predictions"] != digest(OUT / "predictions.json"):
        raise ValueError("Wrong local results")
    r = next(x for x in local["cases"] if x["code"] == "227")

    def ring(points):
        return (np.asarray(points) + r["offset"]).tolist()

    rings = r["rings"]
    if rings["prior"] != rings["new"] or rings["reviewBefore"] != rings["reviewAfter"]:
        raise ValueError("Protected levels changed")
    return dict(
        id="227",
        local=True,
        title="Both levels preserved",
        status="Unchanged · Mooroolbark",
        photo=r["src"],
        size=r["size"],
        before=ring(rings["prior"]),
        after=ring(rings["new"]),
        ref=ring(r["ref"]),
        scores=[100 * r["metrics"][k]["iou"] for k in ("prior", "new")],
        proposal=ring(rings["reviewAfter"]),
        oldScore=100 * r["metrics"]["reviewAfter"]["iou"],
        note="The lower cover and upper alternative remain separate. The tree hides part of the join. Use Upper option to inspect the second footprint.",
    )


def build():
    trial = read(OUT / "challenge.json")
    shifted = read(OUT / "sensitivity.json")
    if (
        trial["model"] != digest(OUT / "model.json")
        or trial["model"] != shifted["model"]
        or trial["earlier"] != digest(PREV / "challenge.json")
        or shifted["earlier"] != digest(PREV / "sensitivity.json")
    ):
        raise ValueError("Stale comparison")
    rows = []
    extra = []
    for (x, p, old), r in zip(targets(), trial["trials"], strict=True):
        if x["kind"] != "stairs":
            continue
        rows.append(render(x, p, old, r))
        for item in shifted["trials"]:
            if item["id"] == x["id"] and item["vertex"] == x["vertex"] and item["evidence"]:
                extra.append(render(x, p, old, item))
    rows.sort(
        key=lambda r: (list(NOTES).index(r["id"]) if r["id"] in NOTES else len(NOTES), r["id"])
    )
    rows.insert(len(NOTES), protected())
    rows.extend(extra)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate key")
    (OUT / "review.js").write_text(
        "const ROOFS = " + json.dumps(rows, separators=(",", ":")) + ";\n"
    )
    print(len(rows), "review cases")


if __name__ == "__main__":
    build()
