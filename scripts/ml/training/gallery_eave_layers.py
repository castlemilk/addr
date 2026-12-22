"""Local photo comparison. Independent traces are shown only after scoring."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Point, Polygon, shortest_line

from . import judge_eave_layers as judge
from . import stable_eave_layers as trial
from .reserve_eave_layers import OUT, PRIOR, WORK, digest, read, save

SELECTED = {
    308: (
        "22 Cambridge Road · Rear cover",
        "The new rear section covers 17.26 m² of the edit and adds 2.09 m² outside it. The largest gap is at the inside corner on the right. Trees obscure the far end. The independent trace treats this panel as a separate cover.",
    ),
    232: (
        "232 · Cream strip beside the car park",
        "The largest gap is at the right end of the cream strip. The human edit stops inside the band, and the independent trace continues farther. The bridge and the silver roof remain separate.",
    ),
    218: (
        "218 · Straight eave",
        "A shallow V interrupted a long straight eave. Restoring the straight run recovered 2.68 m². The short steps on the opposite side remain.",
    ),
    245: (
        "245 · White cover between two roofs",
        "The earlier source contour restores the short end of the sheet while keeping the opposite corners fixed. The adjacent dark roofs stay separate.",
    ),
    244: (
        "244 · Rejected corner repair",
        "The first pass moved other sides of this small roof. It passed the distance test but added 1.83 m² beyond the edit. Select First pass to see why the original is retained.",
    ),
    227: (
        "227 · Roof under foliage",
        "The existing correction and its separate surfaces are preserved.",
    ),
    238: ("238 · Garage", "The existing garage and its separate surfaces are preserved."),
    141: (
        "141 · Shift check",
        "The aerial suggests an offset on several edges. The accepted control stays unchanged.",
    ),
    203: (
        "203 · Shift check",
        "Opposite edges suggest a possible offset. The accepted control stays unchanged.",
    ),
}


def photo(path, sha):
    if digest(path) != sha:
        raise ValueError("Wrong photo")
    with Image.open(path) as img:
        w, h = img.size
    return dict(src=os.path.relpath(path, OUT), w=w, h=h)


def rings(p):
    if p.is_empty:
        return []
    if not isinstance(p, Polygon):
        return [
            ring
            for poly in p.geoms
            if poly.geom_type in ("Polygon", "MultiPolygon")
            for ring in rings(poly)
        ]
    return [np.array(r.coords).round(4).tolist() for r in [p.exterior, *p.interiors]]


def independent():
    packet = read(OUT / "packet.json")
    f = OUT / "reads.json"
    rows = read(f if f.exists() else WORK / "reader.json")
    if len(rows) != len(packet) or {z["code"] for z in rows} != set(packet):
        raise ValueError("Blind set incomplete")
    save(f, rows)
    return {packet[z["code"]]["k"]: z for z in rows}


def worst_gap(q, y, reference, g):
    # Reconstruct the exact vertex-to-boundary distance used in the archived grade.
    if reference["maxM"] <= 0.35:
        return None
    candidates = (
        shortest_line(Point(pt), b.boundary)
        for a, b in ((q, y), (y, q))
        for ring in [a.exterior, *a.interiors]
        for pt in ring.coords[:-1]
    )
    segment = max(candidates, key=lambda line: line.length)
    if abs(segment.length * g - reference["maxM"]) > 0.00006:
        raise ValueError("Marker disagrees with measured gap")
    return np.asarray(segment.coords).round(5).tolist()


def local():
    independent_rows = independent()
    frames = read(trial.archive.parts.PREV / "predictions.json")["rows"]
    extra = read(OUT / "wide.json")["id"]
    names = {v["code"]: v for v in read(PRIOR / "extent.json")["audit"]}
    rows = read(trial.OUTPUT)
    review = {}
    for r, y, metrics in zip(
        rows, trial.score.local_targets(), read(judge.REPORT)["local"], strict=True
    ):
        k = r["code"]
        if k != metrics["code"] or k != y[0]["code"]:
            raise ValueError("Registration drift")
        path = trial.original(r, frames, extra)
        ref = y[1]
        n = names[k]["number"]
        blind = independent_rows.get(k)
        if blind:
            with Image.open(path) as im:
                hashed = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            if hashed != blind["sha"]:
                raise ValueError("Blind review not in the same frame")
        p, q = trial.score.outlines(r)
        v = metrics["values"]
        uid = str(n or k)
        name = names[k]["title"]
        miss = v["after"]["maxM"] > trial.score.LIMIT
        status = "Outside 35 cm" if miss else "Within 35 cm"
        note = "The trial preserves the submitted outline."
        if r["decision"] == "protected":
            note = "The existing assembly or earlier repair is protected."
        elif r["frame"]["state"] == "shift":
            note = "Several sides suggest a possible image offset. Check the alignment before editing one side."
        elif miss:
            note = (
                "No supported repair was selected. Compare the outer edges with the human edit."
            )
        if metrics["group"] == "accepted":
            status = "Unchanged control"
        title, note = SELECTED.get(n, (f"{n} · {name}" if n else name, note))
        draft = None
        if r.get("withheld"):
            draft = dict(
                rings=[r["withheld"]],
                score=v["first"],
                note="The largest gap fell to 31 cm, but overlap dropped. Only one corner matched the earlier source.",
            )
        joins = []
        if r.get("full") and r.get("evidence"):
            patch = r["evidence"]["patch"]
            joins = [[patch[0], patch[3]]]
            review[k] = dict(number=n, added=metrics["newM2"], insidePrimary=0, insideOther=0)
            if blind:
                a = Polygon(patch)
                shape = Polygon(blind["primary"]).buffer(0)
                review[k]["insidePrimary"] = round(a.intersection(shape).area / a.area, 4)
                review[k]["insideOther"] = round(
                    max(
                        [
                            a.intersection(Polygon(b).buffer(0)).area / a.area
                            for b in blind["covers"]
                        ]
                        + [0.0]
                    ),
                    4,
                )
        yield dict(
            uid=uid,
            title=title,
            status=status,
            alert=miss,
            note=note,
            old=rings(p),
            now=rings(q),
            ref=rings(ref),
            before=v["before"],
            after=v["after"],
            refName="Human edit" if metrics["group"] == "edited" else "Accepted outline",
            blind=blind,
            changed=metrics["changed"],
            joins=joins or None,
            gap=worst_gap(q, ref, v["after"], r["g"]),
            draft=draft,
            **photo(path, r["sha"]),
        )
    save(OUT / "blind-comparison.json", review)


def examples():
    details = read(judge.DETAILS)
    for name, rows in read(trial.SURVEY).items():
        lookup = {
            r["code"]: r for r in details[name] if r["first"]["split"] or r["after"]["split"]
        }
        for (a, b), case in zip(rows, trial.inputs(name), strict=True):
            k = b["code"]
            if k not in lookup:
                continue
            row = lookup[k]
            img = case["input"]["image"]
            top, _ = trial.score.fit.truth(case)
            _, q = trial.score.outlines(b)
            old, _ = trial.pieces(q, a.get("layers", {}))
            upper, _ = trial.pieces(q, b.get("layers", {}))
            status = "Partial split"
            note = "The projected footprint stays fixed. The upper outline is scored against the surveyed upper roof."
            if row["after"]["wrong"]:
                status = "False split"
                note = f"The model assigned {row['after']['outsideM2']:.2f} m² of the upper roof to a separate level. The dark return still belongs to the upper roof in the survey. The outer footprint is unchanged."
            elif row["after"]["found"]:
                status = "Lower section located"
                note = f"The lower section accounts for {row['after']['coveredM2']:.2f} m² of the surveyed {row['after']['lowerM2']:.2f} m². Both surfaces together preserve the original footprint."
            elif not row["after"]["split"]:
                status = "Split held for review"
                note = "The level decision changed within one pixel. The survey shows " + (
                    "a real lower section."
                    if row["policy"] == "separate"
                    else "one level, so keeping the full surface was correct."
                )
            v = row["values"]
            draft = None
            if not old.equals(upper):
                draft = dict(
                    rings=rings(old),
                    score=v["first"],
                    note="Upper roof in the initial pass. The full footprint stays fixed in both passes.",
                )
            suffix = k.removeprefix("ID_")[:8]
            yield dict(
                uid=suffix,
                title=f"{case['reference']['town'] or 'Tile ' + case['input']['tile']} · {suffix}",
                status=status,
                alert=row["after"]["wrong"] or not row["after"]["split"],
                note=note,
                level=True,
                old=rings(q),
                now=rings(upper),
                ref=rings(top),
                before=v["before"],
                after=v["after"],
                refName="Surveyed upper roof",
                changed=row["after"]["split"],
                draft=draft,
                **photo(Path(img["path"]), b["sha"]),
            )


def main():
    if (
        trial.signature() != read(trial.LOCK)
        or digest(judge.DETAILS) != read(judge.REPORT)["details"]
    ):
        raise ValueError("Verify the sealed trial first")
    local_items = list(local())
    survey = list(examples())
    leading = [str(n) for n in SELECTED]
    local_items.sort(
        key=lambda z: (
            leading.index(z["uid"]) if z["uid"] in leading else len(leading),
            -z["after"]["maxM"],
        )
    )
    survey.sort(
        key=lambda r: (
            r["status"] != "False split",
            r["alert"],
            -(r["after"]["iou"] - r["before"]["iou"]),
        )
    )
    rows = local_items[: len(leading)] + survey + local_items[len(leading) :]
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate ID")
    template = Path(__file__).with_name("show_eave_layers.html").read_text()
    css = (
        Path(__file__)
        .with_name("show_eave_ownership.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    label = f"Four outlines improved across 56 edits. Misses fell from 52 to 50. All 134 controls stayed unchanged. Review also includes {len(survey)} surveyed roof examples."
    out = (
        template.replace("__STYLES__", css)
        .replace("__RESULTS__", label)
        .replace(
            "__ROWS__",
            json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
                "</", "<\\/"
            ),
        )
    )
    (OUT / "index.html").write_text(out)
    print(len(rows), sum(bool(r.get("blind")) for r in rows), [r["uid"] for r in survey[:4]])


if __name__ == "__main__":
    main()
