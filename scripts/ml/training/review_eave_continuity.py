"""Local photo review. Reference outlines are joined only after prediction."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt
from shapely.geometry import Polygon

from .check_eave_contexts import pairs
from .replay_eave_continuity import last
from .train_eave_continuity import OUT, PREVIOUS, WORK, digest, read, write

CASES = {
    "C0C6942C": (
        "Canopy over the long eave",
        "The right edge resumes below the tree. Both visible ends support a straight continuation. The test clipped the outline beneath the branches.",
    ),
    "7C8679B5": (
        "Shadow beside a pale roof",
        "The long dark strip is outside the grey roof. The starting outline was deliberately extended into this strip. The correction stops at the pale eave.",
    ),
    "9C89FFF2": (
        "Several wings and short returns",
        "The simulated gap is repaired without squaring away the other steps. A separate setback test on this same building exposed two competing outlines that shared a return.",
    ),
    "4A18F7C0": (
        "Shifted edge beside the drive",
        "The angle of the starting line pulled the last corner inside the survey. The adjoining eaves and the photo agree on the roof direction.",
    ),
    "B761B0B8": (
        "A short return beside a long wall",
        "Only the part of the fit cutting inward can move. The opposite extension stays in place.",
    ),
    "1220509F": (
        "Trees beside a stepped edge",
        "The lower eave runs into foliage near the side extension. The model leaves a gap because the proposed repair touches a second possible return. This costs one recovery in exchange for protecting the nearby wing.",
    ),
    "AE6B39CA": (
        "Compound roof",
        "The interrupted side can continue without straightening the other roof wings.",
    ),
    "DB2FEE6B": (
        "A remaining miss",
        "A simulated gap remains on a complex roof. Inspect the survey overlay against the photograph.",
    ),
    "2AA9BA78": (
        "Deep shade",
        "The result agrees with the survey. Almost all the disputed strip is dark. The aerial alone gives little evidence of the edge.",
    ),
    "9BF2ECCE": (
        "Check the date of the survey",
        "The photo appears to show exposed framing. Agreement with the survey does not confirm intact roof cover on the image date. Keep this case out of automatic approval.",
    ),
    "3BB8D481": (
        "Roof beside a dark yard",
        "The excess area was added for this test. The saved photograph remains unchanged.",
    ),
}
SHOP = {
    "A": "Keep the attached frontage and the enclosed shops distinct. The arcade cover still needs a site check.",
    "B": "The stepped rear yards and the shadow beside the western bay stay outside. The depth of the awnings is uncertain.",
    "C": "5A and 5B have coincident lot outlines in plan view. No internal dividing line can be inferred from them.",
    "north": "The eastern eave is partly under trees. The arcade and the boundary between Units 4 and 5 still need independent evidence.",
    "south": "The small projecting entrance stays in the roof outline. Check the eastern service edge beside the tree.",
}


def picture(key, source, old, new, ref, status, expected=None, **kw):
    src = Path(source["path"])
    if digest(src) != source["sha256"]:
        raise ValueError("Wrong review photo")
    with Image.open(src) as img:
        size = img.size
    scores = []
    if ref is not None:
        for geom in [old, new]:
            scores.append(100 * geom.intersection(ref).area / geom.union(ref).area)
        if expected is not None and not np.allclose(scores, expected, atol=0.001):
            raise ValueError("Score does not match drawing " + key)
    title, note = CASES.get(key, ("", ""))
    extra = kw.pop("extra", "")
    entry = dict(
        id=key,
        photo=os.path.relpath(src, OUT),
        size=size,
        scores=scores,
        before=list(old.exterior.coords),
        after=list(new.exterior.coords),
        ref=list(ref.exterior.coords) if ref is not None else [],
        beforeHoles=[list(v.coords) for v in old.interiors],
        afterHoles=[list(v.coords) for v in new.interiors],
        refHoles=[list(v.coords) for v in ref.interiors] if ref is not None else [],
        status=status,
        title=title,
        note=note + extra,
    )
    return dict(entry, **kw)


def display_frame(row, frame):
    """The judge may need more context than the predictor ever saw."""
    photo = last.base.ASSOCIATION / row["src"]
    if digest(photo) != frame["chipSha256"]:
        raise ValueError("Local photo has changed")
    offset = np.array(row["offset"])
    pts = np.vstack([row["ref"], row["after"]]) + offset
    if np.min(pts) >= 0 and (pts < np.array(row["size"])).all():
        return photo, offset
    from .mooroolbark_vicmap_corpus import Archive

    pad = int(np.ceil(max(0.0, -np.min(pts), (pts - row["size"]).max()))) + 64
    archive = Archive()
    extended = dict(
        id=row["id"], bounds=(np.array(frame["bounds"]) + [-pad, -pad, pad, pad]).tolist()
    )
    try:
        if not archive.chip(extended, workspace=WORK):
            raise ValueError("Missing wide Vicmap tiles")
    finally:
        archive.workers.shutdown()
    new = WORK / "chips" / (row["id"] + ".png")
    with Image.open(photo) as old, Image.open(new) as wide:
        if not np.array_equal(
            np.asarray(old), np.asarray(wide)[pad : pad + old.height, pad : pad + old.width]
        ):
            raise ValueError("Misregistered extended photo")
    write(WORK / (row["id"] + "-display.json"), extended)
    return new, offset + pad


def main():
    model = digest(OUT / "model.json")
    records = {
        k: read(OUT / (k + ".json")) for k in ("challenge", "sensitivity", "commercial", "contexts")
    }
    if any(pack["model"] != model for pack in records.values()):
        raise ValueError("Mismatched model")
    selected = {}
    refs = {}
    for (raw, *_), trial in zip(last.targets(), records["challenge"]["trials"], strict=True):
        key = raw["id"][3:11]
        if key not in CASES:
            continue
        ref = from_wkt(raw["reference"])
        refs[key] = raw["image"], ref
        if trial["kind"] != "canopy" or (not trial["evidence"] and key != "1220509F"):
            continue
        if key in selected:
            continue
        status = "Check photo" if key in ("9BF2ECCE", "2AA9BA78") else "Canopy test"
        if not trial["evidence"]:
            status = "Missed"
        selected[key] = picture(
            key,
            raw["image"],
            from_wkt(raw["old"]),
            Polygon(trial["outline"]) if trial["outline"] else from_wkt(raw["old"]),
            ref,
            status + " · simulated",
            [100 * trial[k]["iou"] for k in ("before", "after")],
        )
    for old, new in zip(
        read(PREVIOUS / "sensitivity.json")["trials"], records["sensitivity"]["trials"], strict=True
    ):
        if not new["evidence"]:
            continue
        key = new["id"][3:11]
        photo, ref = refs[key]
        a, b = (item["corners"]["furthestM"] for item in [old, new])
        extra = f" Furthest previously covered corner outside the footprint fell from {a:.2f} m to {b:.2f} m."
        selected[key] = picture(
            key,
            photo,
            Polygon(old["outline"]),
            Polygon(new["outline"]),
            ref,
            "Alignment test · simulated",
            [100 * new[k]["iou"] for k in ("before", "after")],
            extra=extra,
        )
    if records["contexts"]["predictions"] != digest(WORK / "contexts.json"):
        raise ValueError("Different stress test")
    context = read(WORK / "contexts.json")["results"]
    scored = {r["id"]: r for r in records["contexts"]["trials"]}
    for uid, _, (source, ref, _) in pairs():
        key = uid[3:11]
        if key not in CASES:
            continue
        sample = context[uid]
        selected[key] = picture(
            key,
            source["image"],
            Polygon(sample["before"]),
            Polygon(sample["after"]),
            ref,
            ("Recovered" if scored[uid]["after"]["hit"] else "Missed") + " · simulated",
            [100 * scored[uid][k]["iou"] for k in ("before", "after")],
        )
    cards = [selected[k] for k in CASES]
    conflict = read(OUT / "edge-conflict.json")
    import cv2

    from ..roof_eave_continuity import assess_breaks
    from .train_eave_continuity import weights

    image = cv2.imread(conflict["image"]["path"])[:, :, ::-1].copy()
    outline = Polygon(conflict["start"])
    if assess_breaks(outline, image, 0.125, weights()):
        raise ValueError("Shared return no longer protected")
    cards.insert(
        3,
        picture(
            "Return",
            conflict["image"],
            Polygon(conflict["bad"]),
            outline,
            Polygon(conflict["p"]),
            "During development · simulated",
            title="Overlapping proposals",
            note="An early version filled the gap at the end of a real wing. The two options shared an edge. The model now leaves that edge alone. This example uses the first development attempt as its baseline.",
        ),
    )
    source = read(last.base.ASSOCIATION / "cases.json")
    predicted = read(OUT / "predictions.json")["changes"]
    prior = read(PREVIOUS / "predictions.json")["changes"]
    if read(OUT / "local.json")["predictions"] != digest(OUT / "predictions.json"):
        raise ValueError("Stale local replay")
    scores = {r["code"]: r["metrics"] for r in read(OUT / "local.json")["scores"]}
    review = sorted(
        (v for v in source if v["group"] == "edited"),
        key=lambda v: -sum(scores[v["code"]]["new"][k] for k in ("excessM2", "missingM2")),
    )
    if len(review) != 56:
        raise ValueError("Expected all 56 edits")
    with (OUT / "local-review.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "Case",
                "Title",
                "Overlap (%)",
                "Missing (m²)",
                "Outside edit (m²)",
                "Total disagreement (m²)",
                "Review",
            ]
        )
        for r in review:
            code = r["code"]
            m = scores[code]["new"]
            out.writerow(
                [
                    code,
                    r["title"],
                    round(100 * m["iou"], 2),
                    round(m["missingM2"], 2),
                    round(m["excessM2"], 2),
                    round(m["missingM2"] + m["excessM2"], 2),
                    "index.html#" + code,
                ]
            )
    frames = read(last.base.PREV / "predictions.json")["rows"]
    for r in review:
        code = r["code"]
        photo, origin = display_frame(r, frames[r["id"]]["frame"])
        start = Polygon(r["after"], r["holes"])

        def points(q, offset=origin):
            from shapely.affinity import translate

            return translate(q, *offset)

        before, after = [
            last.base.forecast(start, z.get(r["id"], {}))["projected"] for z in (prior, predicted)
        ]
        note = {
            "227": "The two roof levels remain protected. The main footprint is shown. The alternative still scores 87.34%.",
            "238": "The edit includes a large northern section beside the drive. Verify the connection across the smaller central roof before combining levels.",
            "232": "The human edit passes the original right crop edge by 53 pixels at 66–74 Brice. This wider review shows the full frontage. The score uses the original prediction.",
            "311": "The edit follows a short step beside the driveway at the upper left. The model squares across it.",
            "241": "The original proposal still differs from the edit beside the garden and the neighbouring roof. This remains a miss and a false addition.",
        }.get(
            code,
            "The original proposal was retained.",
        )
        measure = scores[code]["new"]
        note += f" Compared with the edit, {measure['missingM2']:.2f} m² is missing and {measure['excessM2']:.2f} m² falls outside."
        cards.append(
            picture(
                code,
                dict(path=str(photo), sha256=digest(photo)),
                points(before),
                points(after),
                points(Polygon(r["ref"], r["refHoles"])),
                "Mooroolbark · human edit",
                [100 * scores[code][k]["iou"] for k in ("prior", "new")],
                title="Protected roof levels" if code == "227" else r["title"],
                note=note,
                local=True,
            )
        )
    for s in records["commercial"]["sites"]:
        address = s["address"]
        n = s["count"]["after"]
        cards.append(
            picture(
                s["site"],
                dict(path=s["photo"], sha256=s["sha"]),
                Polygon(s["before"]),
                Polygon(s["after"]),
                None,
                "Shared roof · coverage only",
                title=address,
                lots=s["lots"],
                links=n,
                note=SHOP[s["site"]] + f" All {n} address links retained their covered area.",
            )
        )
    if len({r["id"] for r in cards}) != len(cards):
        raise ValueError("Non-unique cards")
    (OUT / "review.js").write_text(
        "const ROOFS = " + json.dumps(cards, separators=(",", ":")) + ";\n"
    )
    print(len(cards), "review cards")


if __name__ == "__main__":
    main()
