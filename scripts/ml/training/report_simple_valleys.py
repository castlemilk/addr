"""Show the junction on its source aerial and publish paired validation results."""

import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_simple_valleys as trial
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_structure import font

OUT = trial.OUT
BASE, NATIVE, NEW = trial.VERSIONS
POT = "#172f32"
RIDGE = "#8ff4e5"
VALLEY = "#ffbd69"
SCENE = "http://127.0.0.1:3008/scenes?scene=house-30286&object=37ff5c02f77869d5&layer=model&valleys=simplegables&frame=all&lots=all&status=all"


def draw_lines(img, origin, scale, segments, color):
    pen = ImageDraw.Draw(img)
    for p in segments:
        a, b = (np.array(p) - origin) / scale
        pts = [tuple(a), tuple(b)]
        pen.line(pts, fill=POT, width=5)
        pen.line(pts, fill=color, width=3)
        for x, y in pts:
            pen.ellipse((x - 2.6, y - 2.6, x + 2.6, y + 2.6), fill=color, outline=POT, width=1)


def picture(row, *, folder=OUT, ensemble=NEW, label="v43 with laser heights"):
    a, t = row["panel"], row["tile"]
    with trial.roster.area(a) as key:
        for uid, im, _roof, g, ref, _, _ in trial.old.first.references(key, t):
            if uid != row["id"]:
                continue
            result = row[ensemble]
            valley = [q["points"] for q in result["lines"] if q["kind"] == "valley"]
            relevant = [
                q["points"] for q in result["lines"] if q["id"].startswith("cross-gable-ridge-")
            ]
            xy = np.array(valley + relevant + ref["valley"]).reshape(-1, 2)
            bounds = [*(xy.min(0) - 3.3 / g), *(xy.max(0) + 3.3 / g)]
            w, h = 310, 245
            original, origin, scale = crop(im, bounds, (w, h))
            paper = Image.new("RGB", (4 * w + 5 * 12, h + 104), "#f6f5ef")
            d = ImageDraw.Draw(paper)
            d.text(
                (12, 9),
                "Where the smaller gable meets the main roof",
                font=font(22, True),
                fill=POT,
            )
            for i, title in enumerate(("Original aerial", "v42.1", label, "Survey reference")):
                img = original.copy()
                if i in (1, 2):
                    graph = row[BASE if i == 1 else ensemble]
                    draw_lines(
                        img,
                        origin,
                        scale,
                        [q["points"] for q in graph["lines"] if q["kind"] == "ridge"],
                        RIDGE,
                    )
                    draw_lines(
                        img,
                        origin,
                        scale,
                        [q["points"] for q in graph["lines"] if q["kind"] == "valley"],
                        VALLEY,
                    )
                elif i == 3:
                    draw_lines(img, origin, scale, ref["ridge"], RIDGE)
                    draw_lines(img, origin, scale, ref["valley"], VALLEY)
                x = 12 + i * (w + 12)
                d.text((x, 43), title, font=font(17, True), fill=POT)
                paper.paste(img, (x, 68))
            bottom = 76 + h
            for x, col, label in [(13, RIDGE, "Ridge"), (124, VALLEY, "Valley")]:
                d.line([(x, bottom + 9), (x + 24, bottom + 9)], fill=POT, width=6)
                d.line([(x, bottom + 9), (x + 24, bottom + 9)], fill=col, width=4)
                d.text((x + 32, bottom), label, font=font(15), fill=POT)
            d.text((4 * w - 197, bottom), "28141EF5   ·   © swisstopo", font=font(14), fill=POT)
            paper.save(folder / "28141ef5.jpg", quality=95)
            predicted, matched, lines = trial.old.former.line_audit(ref, result, "ridge", g)
            index = next(
                (i for i, q in enumerate(lines) if q["id"].startswith("cross-gable-ridge-")), None
            )
            mark = next((r for r, i in matched.items() if i == index), None)
            if mark is not None:
                return trial.old.first.old.metric.measure(
                    [(np.asarray(ref["ridge"][mark]) * g).tolist()], [predicted[index]]
                )
            return None
    raise ValueError("Original roof image unavailable")


def format_row(name, panel, v):
    a, b = panel[BASE]["valley"], panel[v]["valley"]
    return f"| {name} | {panel['roofs']} | {a['coveredM']:.1f} → {b['coveredM']:.1f} of {b['markedM']:.1f} | {a['missed']} → {b['missed']} | {a['contradicted']} → {b['contradicted']} | {a['full']} → {b['full']} |"


def report():
    trial.verify()
    rows = saved(OUT / "drawings.json.gz")
    scores = saved(OUT / "scores.json.gz")
    target = next(r for r in rows if r["id"] == trial.TARGET)
    wing_ridge = picture(target)
    results = json.loads((OUT / "comparison.json").read_bytes())
    detail = json.loads((OUT / "28141ef5.json").read_bytes())
    bends = json.loads((OUT / "cambridge.json").read_bytes())
    audit = json.loads((OUT / "29-valley-audit.json").read_bytes())
    eight = json.loads((OUT / "eight-valleys.json").read_bytes())
    training = json.loads((OUT / "training.json").read_bytes())
    seam_calibration = json.loads((OUT / "measured-seam-calibration.json").read_bytes())
    header = "| Roof group | Roofs | Marked valley length covered, m | Misses | Confirmed false valleys | Full lines |\n|---|---:|---:|---:|---:|---:|"
    names = (
        "Mooroolbark human edits",
        "Original 691 surveys",
        "Earlier 288 surveys",
        "Fresh 96 surveys",
    )
    tables = {
        v: header + "\n" + "\n".join(format_row(n, results[n], v) for n in names)
        for v in (NEW, NATIVE)
    }
    old, ff = detail[BASE][3], detail[NEW][3]
    named = results["28141EF5"]
    wing = next((p for p in target["wing"] if "ridge" in p), None)
    matched = sum(r[NEW]["matched"] for r in eight)
    missing = sum(r[NEW] is not None for r in audit)
    this = bends[NEW]["material"]
    prev = bends[BASE]["material"]
    wing_drawings = [r for r in rows if r["wing"]]
    structures = {v: [r[v]["structure"] for r in scores] for v in trial.VERSIONS}
    geom = structures[NEW]
    # Use the complete scoring result to report both absolute and incremental recall.
    refs = results["Fresh 96 surveys"][NEW]["valley"]["marked"]
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "panel",
                "roof",
                "version",
                "marked valleys",
                "matches",
                "misses",
                "confirmed false",
                "unconfirmed",
                "full",
                "marked metres",
                "covered metres",
            ]
        )
        for r in scores:
            for v in trial.VERSIONS:
                m = r[v]["valley"]
                w.writerow(
                    [
                        r["panel"],
                        r["id"],
                        v,
                        m["marked"],
                        m["matched"],
                        m["missed"],
                        m["contradicted"],
                        m["unconfirmed"],
                        len(m["whole"]),
                        m["markedM"],
                        m["coveredM"],
                    ]
                )
    audit_receipt = dict(
        predictions=trial.model.DIGEST(OUT / "drawings.json.gz"),
        scoring=trial.model.DIGEST(trial.__file__),
        imageRegistration=trial.model.DIGEST(trial.roster.__file__),
        scores=trial.model.DIGEST(OUT / "scores.json.gz"),
        junctionRidge=wing_ridge,
    )
    atomic_json(OUT / "scoring-receipt.json", audit_receipt)
    text = f"""# Cross-gables and straight roof lines

On 28141EF5 the smaller gable meets the side of the larger pitched roof. Its two sloping faces make a ridge. Each face meets the main roof on a separate valley. The three creases meet at a common point. This is a local hypothesis that the photograph and surface heights can test.

![Original roof, earlier and new drawings, and independent survey](28141ef5.jpg)

The previously missed outer valley measures {ff["markedM"]:.2f} m in the survey. v42.1 covered {old["coveredM"]:.2f} m of it. v43 covers {ff["coveredM"]:.2f} m and draws {ff["drawnM"]:.2f} m. Its full-line result is **{"pass" if ff["full"] else "below 90%"}**. From the aerial and outline alone the model draws {detail[NATIVE][3]["drawnM"]:.2f} m. The two-sided laser profile provides an independent stopping point.

{f"The two valleys and the {wing['measuredSpanM']:.2f} m smaller-gable ridge meet at one point. Both sides of the ridge fall away at {wing['bothSidesFall']:.0%} of the sampled interior sections." if wing else "The smaller-gable ridge is awaiting sufficient evidence for automatic drawing."} {f"The extra ridge matches a surveyed crest, covering {wing_ridge['coveredM']:.2f} m of its {wing_ridge['markedM']:.2f} m." if wing_ridge else ""} Across the four surveyed valley spans on this roof, covered length changed from {named[BASE]["valley"]["coveredM"]:.2f} m to {named[NEW]["valley"]["coveredM"]:.2f} m of {named[NEW]["valley"]["markedM"]:.2f} m. Misses changed from {named[BASE]["valley"]["missed"]} to {named[NEW]["valley"]["missed"]}. [Measurements of all four spans](28141ef5.json)

## Valley results against v42.1

The same footprints and aerials were used for each pair. The six Mooroolbark human edits have aerial evidence only. The Swiss comparison adds independently acquired laser surface heights. The last 96 roofs, containing {refs} surveyed valleys, were reserved before fitting. [Aerial and survey sources](source.json) · [Laser acquisitions](height-sources.json)

{tables[NEW]}

{matched} of the eight recovered valleys still match, with {sum(r[NEW]["full"] for r in eight)} full-length matches. Of the specific 29 false valleys remaining from v41 on the original 691 roofs, {29 - missing} cleared and {missing} still match a false line. This ledger checks identifiers and replacement geometry. [Eight surveyed valleys](eight-valleys.json) · [Each of the 29 false lines](29-valley-audit.json)

## What the aerial alone can do

{tables[NATIVE]}

## The straight ridge at 29 Cambridge Road

v43 follows v41’s single straight crest at this junction. The saved local edit marks a bend. Against the six edited ridges longer than one metre, v42.1 matched {len(prev["matches"])} and v43 matches {len(this["matches"])}. Ridge length covered changes from {prev["coveredM"]:.2f} m to {this["coveredM"]:.2f} m of {this["markedM"]:.2f} m. The saved human edit is the scoring reference. [Open the drawing in Scenes]({SCENE}) · [Cambridge ridge scores](cambridge.json)

## Training and geometry

The two local classifiers learned from {len(training["trainingIds"])} separate fitting roofs and were calibrated on {len(training["validationIds"])} others. Together these supplied {training["samples"]["train"]["stations"]:,} training cross-sections. The inherited intersection detector had been fitted on {seam_calibration["measuredTrainingRoofs"]:,} roofs, including {seam_calibration["additionalPriorTrainingRoofs"]} beyond the current fitting group. Its fitting buildings are disjoint from this evaluation and calibration. [Model fit](training.json) · [Measured-cut calibration](measured-seam-calibration.json)

The aerial model follows straight shared face boundaries. A valley can continue straight through an intermediate face junction, and the projected side eave of a smaller gable helps locate its end. With heights, a valley requires the roof to rise on both sides. At a candidate gable junction the model tests the opposite height pattern for the ridge, fits the intersection of three planes, and checks that the resulting lines bound real faces. Whole-roof replacement by a four-plane template did not pass development and was disabled. [Template results](wing-calibration.json)

On {len(rows):,} paired roofs, {len(wing_drawings)} received an added gable ridge or a replacement by a measured wing layout. The new drawing had {sum(s["withoutTwoFaces"] for s in geom)} classified folds without two incident faces, {sum(s["detachedApexes"] for s in geom)} detached apex points, and {sum(s["overlapM2"] for s in geom):.4f} m² of accumulated face overlap. [All roof scores](per-roof.csv) · [Frozen predictions](first-drawing-seal.json)

A matched valley has the correct type, a direction within 10°, at most 0.50 m lateral separation, and at least half of each span covered. A full line has at least 90% coverage in both directions. Marked length covered also credits partial aligned segments. Local human edits can be partial, so unconfirmed predictions are listed separately in the per-roof scores.

The Swiss input uses a 0.5 m surface raster derived from airborne LiDAR. The reference roof geometry comes from the separate building survey. Roof identity and two-dimensional footprint registration were fixed before inference. Reference folds were opened after the paired predictions had been sealed on the fresh sheet. One fresh polygon had a repeated hole vertex in the survey export. The scorer verified exact geometric equality at zero tolerance and used the frozen input’s encoding. All 96 buildings were scored. [Scoring receipt](scoring-receipt.json) [swisstopo surface raster](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster) · [swisstopo building geometry](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta)
"""
    (OUT / "README.md").write_text(text)


if __name__ == "__main__":
    report()
