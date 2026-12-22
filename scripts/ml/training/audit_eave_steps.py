"""Export local review suggestions after judging. Never edit the Fieldwork documents."""

import csv
import json
from urllib.parse import urlencode

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import check_eave_steps as replay
from .backtest_shadow_eaves import stream
from .check_eave_steps import OUT, WORK, prior, read, verify
from .small_eave_returns import corners

PROJECT = "mooroolbark-review"
URL = "https://fieldwork-annotations.ben-ebsworth.workers.dev/?"
NOTES = {
    "r1012-7-corner-232-p25740262": (
        "65 Cambridge Road",
        "The lower edge now follows both projections. Check the remaining narrow gap at the left eave and the outer ends of the projections.",
    ),
    "r1012-7-corner-163-pa340da45": (
        "37A Swinburne Avenue",
        "The upper cover now projects beyond the main eave. The left end is inferred from a taper. Check the smaller steps on its left and the right side of the house.",
    ),
    "r1012-7-corner-170-pfa2fce47": (
        "Corner 170",
        "The proposal recovers most of the upper-left garden recess. Check both inside corners against the foliage and the narrow strip on the right.",
    ),
    "r1012-7-corner-123-pd19fc2e7": (
        "Unit 3, 63 Cambridge Road",
        "The projection now stops at the driveway. Check the dark edge where the two roof sections meet.",
    ),
    "r1012-7-corner-117-p93370f4f": (
        "Unit 5, 208 Hull Road",
        "Check the small step on the lower left. The outline now follows the recess, but the original trace still fits the long edge more closely.",
    ),
    "roof-eave-9b97755d714378d1730be22b": (
        "21A Sweetland Road",
        "No original detector trace was available. Check the rear extension and the stepped front eave.",
    ),
}


PHOTO_NOTES = {
    "7A8476FA": "The corner matches, but the change cuts 0.08 m² of surveyed roof.",
    "4C837F64": "The lower-right corner is 1.00 m from the survey. The change cuts 1.06 m² of roof.",
    "F30FFCA7": "The upper-left corner is 0.78 m from the survey, just outside the 0.75 m tolerance. The change cuts 0.25 m² of roof.",
}


def rings(shape):
    return [list(shape.exterior.coords)] + [list(r.coords) for r in shape.interiors]


def parts(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [rings(geom)]
    return [p for q in getattr(geom, "geoms", []) for p in parts(q)]


def mismatch(truth, proposal, g):
    a, b = corners(truth, g), corners(proposal, g)
    d = np.linalg.norm(a[:, None] - b[None], axis=2) * g
    i, j = linear_sum_assignment(np.where(d <= 0.75, d, 10000.0))
    take = d[i, j] <= 0.75
    missed = np.delete(a, i[take], axis=0).tolist()
    extra = np.delete(b, j[take], axis=0).tolist()
    return missed, extra


def case(uid, photo, ref, baseline, new, g, note, detector=None):
    truth = prior.footprint(ref)
    data = dict(id=uid, photo=photo, note=note)
    w, h = photo["size"]
    outlines = {"before": baseline, "after": new}
    if detector is not None:
        outlines["detector"] = detector
    for key, shape in outlines.items():
        missing, extra = mismatch(truth, shape, g)
        score = prior.metric(truth, shape, g)
        if (len(missing), len(extra)) != (score["misses"], score["extras"]):
            raise ValueError("Different corner pairing")
        data[key] = dict(
            rings=rings(shape),
            missed=missing,
            extra=extra,
            missingRoof=parts(truth.difference(shape)),
            outside=parts(shape.difference(truth)),
            score=score,
            excess=shape.difference(truth).area * g * g,
            omitted=truth.difference(shape).area * g * g,
        )
    # The two scores use the same reference vertices and pairing rule. Identify
    # which specific marked corners the original trace still had, even on a
    # roof where the final drawing has the same total number of matches.
    if detector is not None:
        data["lost"] = [p for p in data["after"]["missed"] if p not in data["detector"]["missed"]]
    data["truth"] = rings(truth)
    change = baseline.symmetric_difference(new)
    if not change.is_empty:
        a, b, c, d = change.bounds
        size = min(w, h, max(c - a, d - b) * 1.22 + 12)
        data["focus"] = [
            max(0, min(w - size, (a + c - size) / 2)),
            max(0, min(h - size, (b + d - size) / 2)),
            size,
            size,
        ]
    return data


def export():
    verify(OUT / "lock.json", replay.LOCK)
    lock = read(OUT / "lock.json")
    drawings = read(WORK / "local-drawings.json")
    prior.prior.test_inputs()
    refs = prior.labels("local")
    verify(prior.OUT / "guides.json", prior.GUIDES)
    guides = read(prior.OUT / "guides.json")
    gallery = []
    records = []
    for r in read(prior.prior.OUT / "local-inputs.json"):
        uid = r["id"]
        drawing = drawings[uid]
        if prior.signature(drawing) != lock["decisions"]["local"][uid]:
            raise ValueError("Changed prediction")
        z = refs[uid]
        result = replay.measure(r, drawing, z)
        a, b = result["before"], result["after"]
        tag = "mooroolbark-roof-eaves" if uid.startswith("roof-eave-") else "review-2026-10-08"
        link = URL + urlencode(dict(project=PROJECT, tag=tag, item=uid))
        name, note = NOTES.get(uid, ("Fieldwork " + uid.split("-p")[0], ""))
        reason = (
            "Inspect change"
            if result["changed"]
            else "Missed corners"
            if b["misses"]
            else "Extra corners"
            if b["extras"]
            else "Excess area"
            if b["residual"]
            else "Compare edges"
        )
        records.append(
            dict(
                id=uid,
                annotation=z["annotation"],
                revision=z["revision"],
                status=z["status"],
                photo=z["photo"],
                group=z["group"],
                action=reason,
                changed=result["changed"],
                before_pct=round(a["iou"] * 100, 4),
                after_pct=round(b["iou"] * 100, 4),
                detector_pct=None,
                lost_after_detection=None,
                misses_before=a["misses"],
                misses_after=b["misses"],
                extras_before=a["extras"],
                extras_after=b["extras"],
                excess_before=round(a["excess"], 4),
                excess_after=round(b["excess"], 4),
                residual=b["residual"],
                marked_area_cut=round(result["removedRoof"], 6),
                outside_added=round(result["addedBackground"], 6),
                false_cut=result["falseCut"],
                note=note,
                fieldwork=link,
            )
        )
        if z["group"] != "edited":
            continue
        path = prior.prior.OUT / "photos" / (uid + ".png")
        verify(path, z["photo"])
        size = [r["bounds"][i + 2] - r["bounds"][i] for i in (0, 1)]
        guide = guides[uid]
        if guide and (
            guide["frame"] != r["sourceFrame"]
            or guide["photo"] != z["photo"]
            or guide["revision"] != 1
        ):
            raise ValueError("Original trace belongs to a different image or revision")
        data = case(
            uid,
            dict(src="../eave-choice/photos/" + uid + ".png", size=size),
            z,
            prior.footprint(drawing["before"]),
            prior.footprint(drawing["after"]),
            r["metresPerPixel"],
            note,
            prior.footprint(guide) if guide else None,
        )
        data.update(
            name=name,
            link=link,
            revision=z["revision"],
            reason=reason,
            changed=result["changed"],
            residual=b["residual"],
        )
        if guide:
            records[-1]["detector_pct"] = round(data["detector"]["score"]["iou"] * 100, 4)
            records[-1]["lost_after_detection"] = len(data["lost"])
        gallery.append(data)
    gallery.sort(
        key=lambda r: (
            not r["changed"],
            list(NOTES).index(r["id"]) if r["id"] in NOTES else 100,
            -len(r["after"]["missed"]),
            -len(r["after"]["extra"]),
            -r["after"]["excess"],
        )
    )
    # Show every photo-only suggestion, including the failures.
    out = read(WORK / "blind-decisions.json")
    for r in stream(OUT / "inputs.jsonl.gz"):
        uid = r["id"]
        if prior.signature(out[uid]) != lock["decisions"]["blind"][uid]:
            raise ValueError("Changed challenge")
        trial = out[uid]["checked"].get("trial")
        if trial and trial["drawn"]:
            im = replay.image(r)
            dest = OUT / "photos" / (uid + ".png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = WORK / "blind" / r["tile"] / (uid + ".png")
            verify(src, r["image"]["sha256"])
            dest.write_bytes(src.read_bytes())
            data = case(
                uid,
                dict(src="photos/" + dest.name, size=im.size),
                r["eave"],
                prior.footprint(trial["input"]),
                prior.footprint(trial["drawn"]["shape"]),
                r["metresPerPixel"],
                "Photo-only test on a deliberately straightened outline. "
                + PHOTO_NOTES.get(
                    uid[3:11], "Check both ends against the survey before accepting."
                ),
            )
            data.update(name="Swiss roof " + uid[3:11], reason="Photo test", changed=True)
            gallery.append(data)
    with (OUT / "local.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (OUT / "cases.js").write_text(
        "const cases = " + json.dumps(gallery, allow_nan=False, separators=(",", ":")) + ";\n"
    )
    print(len(records), len(gallery))


if __name__ == "__main__":
    export()
