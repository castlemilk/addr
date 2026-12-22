"""Build read-only comparisons from the frozen drawings and source pixels."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import from_wkt
from shapely.geometry import Polygon

from .blind_lower_sections import DIR, TILES
from .collect_lower_sections import GROUPS, OUT, PREVIOUS, SOURCE, WORK, digest, read
from .replay_eave_continuity import last
from .shadow_eave_reference import surface


def verify(card):
    ref = Polygon(card["ref"], card["refHoles"])
    for i, field in enumerate(("before", "after")):
        p = Polygon(card[field], card[field + "Holes"])
        if (
            not p.is_valid
            or abs(p.intersection(ref).area / p.union(ref).area * 100 - card["scores"][i]) > 1e-5
        ):
            raise ValueError(("Incorrect comparison", card["id"]))
    with Image.open(OUT / card["photo"]) as im:
        if list(im.size) != card["size"]:
            raise ValueError("Wrong image")
    return card


def local():
    cards = json.loads(
        (PREVIOUS / "review.js").read_text().removeprefix("const ROOFS = ").rstrip(";\n")
    )
    scores = read(OUT / "local.json")["scores"]
    edits = {r["code"]: r for r in scores if r["group"] == "edited"}
    for c in cards:
        k = c["id"]
        if k not in edits:
            continue
        b, a = [edits[k]["metrics"][key] for key in ("prior", "new")]
        c.update(
            photo="../" + c["photo"],
            before=c["after"],
            beforeHoles=c["afterHoles"],
            scores=[100 * b["iou"], 100 * a["iou"]],
            status="Unchanged",
            missing=[b["missingM2"], a["missingM2"]],
            outside=[b["excessM2"], a["excessM2"]],
        )
        c.pop("addition", None)
        c.pop("seam", None)
        c["note"] = {
            "227": "The main outline retains the two roof levels. Its separate review alternative stays at 87.34% overlap.",
            "238": "The northern cover beside the driveway remains separate from the building with solar panels. It may be a garage. Its use and roof height remain unverified.",
        }.get(
            k,
            "The earlier footprint is retained. Use the human edit and difference layers to inspect the remaining gaps.",
        )
        yield verify(c)
    cases = read(last.base.ASSOCIATION / "cases.json")
    early = read(OUT / "first/predictions.json")
    checks = read(OUT / "predictions.json")["checks"]
    for r in cases:
        if r["group"] != "accepted":
            continue
        uid = r["id"]
        offset = np.array(r["offset"])
        photo = last.base.ASSOCIATION / r["src"]
        held = checks.get(uid, {}).get("reason")
        part = None
        if uid in early["changes"] and held:
            ev = early["changes"][uid]["evidence"]
            photo = SOURCE / "chips" / (uid + ".png")
            offset = np.array(ev["offset"])
            part = (np.array(ev["attached"]) + offset).tolist()
        pts = (np.array(r["after"]) + offset).tolist()
        holes = [(np.array(z) + offset).tolist() for z in r["holes"]]
        yield verify(
            dict(
                id=r["code"],
                photo=os.path.relpath(photo, OUT),
                local=True,
                control=True,
                size=list(Image.open(photo).size),
                before=pts,
                after=pts,
                ref=(np.array(r["ref"]) + offset).tolist(),
                refHoles=[(np.array(z) + offset).tolist() for z in r["refHoles"]],
                beforeHoles=holes,
                afterHoles=holes,
                scores=[100, 100],
                status="Review separately" if part else "Unchanged",
                title="White cover between buildings" if part else "Accepted local control",
                held=part,
                note="A second roof edge lies about 1.05 m beyond the white cover. The dashed outline is a separate suggestion. The accepted outline stays intact."
                if part
                else "This control checks stability against a previously accepted outline.",
            )
        )


def outlines(k, photo, p, q, t, status, title, note, *, section=None, held=None):
    card = dict(
        id=k,
        photo=os.path.relpath(photo, OUT),
        size=list(Image.open(photo).size),
        scores=[100 * r.intersection(t).area / r.union(t).area for r in (p, q)],
        before=list(p.exterior.coords),
        after=list(q.exterior.coords),
        ref=list(t.exterior.coords),
        beforeHoles=[],
        afterHoles=[],
        refHoles=[],
        title=title,
        status=status,
        note=note,
        held=held,
        missing=[t.difference(r).area * 0.125**2 for r in (p, q)],
        outside=[r.difference(t).area * 0.125**2 for r in (p, q)],
    )
    if section:
        card.update(addition=section, seam=[section[0], section[-2]])
    return verify(card)


def survey():
    results = read(OUT / "stress.json")
    assert results["forecast"] == digest(OUT / "stress-predictions.json")
    forecasts = read(OUT / "stress-predictions.json")["groups"]
    prior = read(PREVIOUS / "stress-predictions.json")["groups"]
    for group in GROUPS[2:]:
        raw = read(SOURCE / (group + ".json"))["items"]
        photos = read(WORK / (group + "-images.json"))["photos"]
        candidates = {r["key"]: r["q"] for r in read(WORK / (group + ".json"))["rows"]}
        for r in results["rows"]:
            if r["group"] != group:
                continue
            k = r["key"]
            uid = r["uid"]
            code = uid[3:11]
            photo = Path(photos[uid]["path"])
            if digest(photo) != photos[uid]["sha256"]:
                raise ValueError("Aerial changed")
            label = raw[int(k)]
            old = prior[group]["selected"].get(k)
            pred = forecasts[group]["proposals"].get(k, {}).get("mapped", {})
            p = Polygon(old["outline"]) if old else from_wkt(label["start"])
            q = Polygon(pred["outline"]) if "outline" in pred else p
            target = from_wkt(label["reference"])
            status = (
                "Recovered"
                if r["mapped"]["recovered"]
                else "Partial"
                if r["mapped"]["changed"]
                else "Missed"
            )
            title = "Lower roof section"
            note = (
                "The darker and lighter roof areas are assessed as one projected footprint. The dashed join preserves the change of level."
                if pred.get("part")
                else "Retained from the earlier model."
                if old
                else "A close proposal did not pass selection."
                if r["viable"]
                else "No proposed strip recovered enough of the lower level."
            )
            if r["kind"] == "intact":
                status = "Retained"
                title = "Complete survey roof"
                note = (
                    "The suggested strip overlaps another mapped building."
                    if r["deferred"] == "neighbour"
                    else "The side edges or competing spans give too little support for adding this section."
                )
            if pred.get("adjusted"):
                title = "Lower roof between neighbouring units"
                note = "The strip was narrowed at both sides to keep at least 25 cm clear of mapped neighbours. The dashed line marks the original eave."
            if code == "509DD56C":
                title = "Partial-width lower roof"
                note = "The lower grey roof stops short of both corners of the house. The dashed line marks its join with the main roof. The small roof to the left stays separate."
            if code == "5B31E6A8":
                note = "The added section meets the recovery threshold, but it overshoots the survey at the join. Use Show differences to see the excess."
            held = candidates[k][pred["index"]] if pred.get("deferred") else None
            yield outlines(
                code, photo, p, q, target, status, title, note, section=pred.get("part"), held=held
            )


def recover_photo(uid, tile):
    path = next(p for loc in TILES for p in Path(loc).glob(tile + ".roofs.json"))
    raw = dict(read(path))[uid]
    g = 0.125
    p = surface(raw, np.zeros(2), g)[0][2].simplify(0.12 / g)
    lo = np.floor(np.array(p.bounds[:2]) + [0, 1000 / g] - 15 / g)
    hi = np.ceil(np.array(p.bounds[2:]) + [0, 1000 / g] + 15 / g)
    w, h = (hi - lo).astype(int)
    crop = Window(*(lo * g * 10), w * g * 10, h * g * 10)
    with rasterio.open(path.with_name(tile + ".tif")) as raster:
        rgb = np.moveaxis(
            raster.read((1, 2, 3), window=crop, out_shape=(3, h, w), resampling=Resampling.average),
            0,
            2,
        ).copy()
    item = next(r for r in read(DIR / (tile + "-inputs.json"))["items"] if r["uid"] == uid)
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == item["sha"]
    Image.fromarray(rgb).save(DIR / (uid[3:11] + ".png"))
    return DIR / (uid[3:11] + ".png")


def wide_gallery():
    data = read(OUT / "wide.json")
    if data["forecast"] != digest(OUT / "wide-predictions.json"):
        raise ValueError("Changed wide run")
    cases = iter(data["changed"])
    tile = None
    for pred in read(OUT / "wide-predictions.json")["rows"]:
        if tile != pred["tile"]:
            tile = pred["tile"]
            rows = iter(
                zip(
                    read(DIR / (tile + "-inputs.json"))["items"],
                    read(DIR / (tile + "-labels.json")),
                    strict=True,
                )
            )
        r, label = next(rows)
        assert r["uid"] == pred["uid"] == label["uid"]
        if not any((pred[stage] or {}).get("outline") for stage in ("initial", "final")):
            continue
        stats = next(cases)
        if not stats["mapped"]["changed"]:
            continue
        uid = pred["uid"]
        p = from_wkt(r["p"])
        t = from_wkt(label["reference"])
        section = pred["final"]["part"]
        key = uid[3:11] + ("-L" if label["kind"] == "level" else "")
        severity = stats["mapped"]
        title = "Upper level only" if label["kind"] == "level" else "Complete starting roof"
        status = (
            "False addition"
            if severity["false"]
            else "Recovered"
            if severity["recovered"]
            else "Partial"
        )
        note = "This independent test starts with the supplied outline and 15 m of surrounding imagery. "
        if severity["false"]:
            note += "The outlined strip falls outside the mapped target. Keep it out of the footprint until its use and connection can be checked."
        else:
            note += "Use the Survey button to check the proposed section against the lower level."
        c = outlines(
            key,
            recover_photo(uid, tile),
            p,
            Polygon(pred["final"]["outline"]),
            t,
            status,
            title,
            note,
            section=section,
        )
        c["wideTrial"] = True
        yield c


def gallery():
    cards = list(survey()) + list(local()) + list(wide_gallery())
    order = [
        "509DD56C",
        "2E461E16",
        "24427F46",
        "131",
        "227",
        "238",
        "5B31E6A8",
        "35968D9D",
        "4CA1BB6F-L",
    ]
    cards.sort(
        key=lambda c: (
            order.index(c["id"])
            if c["id"] in order
            else 10
            + int(c.get("local", False)) * 5
            + int(c.get("control", False))
            + int(c["status"] in ("Missed", "Retained"))
        )
    )
    assert (
        len({r["id"] for r in cards}) == len(cards)
        and sum(bool(c.get("local")) for c in cards) == 190
    )
    (OUT / "review.js").write_text(
        "const ROOFS = "
        + json.dumps(cards, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    with (OUT / "review.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Case",
                "Source",
                "Status",
                "Before overlap %",
                "After overlap %",
                "Before missing m²",
                "After missing m²",
                "Before outside m²",
                "After outside m²",
                "Review",
            ]
        )
        for c in cards:
            w.writerow(
                [
                    c["id"],
                    "Control"
                    if c.get("control")
                    else "Human edit"
                    if c.get("local")
                    else "Wide survey"
                    if c.get("wideTrial")
                    else "Survey",
                    c["status"],
                    *[
                        round(v, 4)
                        for key in ("scores", "missing", "outside")
                        for v in c.get(key, [0, 0])
                    ],
                    "index.html#" + c["id"],
                ]
            )
    print(len(cards), "verified comparisons")


if __name__ == "__main__":
    gallery()
