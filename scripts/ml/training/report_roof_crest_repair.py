"""Publish the v41 comparison with the named local edit and individual valley regressions."""

import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from . import evaluate_roof_crest_repair as trial
from . import report_roof_joint_topology as charts
from .prepare_parallel_folds import saved
from .report_missing_valleys import NAMES, local_viewer
from .report_roof_structure import font

OUT, BASE, NEW = trial.OUT, trial.BASE, trial.NEW
KINDS = ("ridge", "apex", "valley", "hip", "faces")


def feature_table(before, after):
    def confirmed(row):
        return {k: ({"contradicted": "—", **v} if k != "faces" else v) for k, v in row.items()}

    return [
        row.replace("— → —", "—")
        for row in charts.feature_table(confirmed(before), confirmed(after))
    ]


def return_detail(photo, ref, drawing, g, ids):
    """Enlarge the same source pixels around the remaining substantial marks."""
    if not ids:
        return
    target = np.asarray(ref["ridge"])[ids]
    low = target.min(axis=(0, 1)) - 1.6 / g
    high = target.max(axis=(0, 1)) + 1.6 / g
    w, h = 245, 225
    step = max((high - low) / np.array([w, h]))
    origin = 0.5 * (low + high - np.array([w, h]) * step)
    raw = photo.transform(
        (w, h),
        Image.Transform.AFFINE,
        (step, 0, origin[0], 0, step, origin[1]),
        resample=Image.Resampling.BICUBIC,
    ).convert("RGB")
    sheet = Image.new("RGB", (3 * (w + 12) + 12, h + 58), "#f5f4ef")
    d = ImageDraw.Draw(sheet)
    for j, (label, spans) in enumerate(
        (
            ("Native aerial", []),
            ("Automatic ridge", [q["points"] for q in drawing["lines"] if q["kind"] == "ridge"]),
            ("Two edited ridge spans", target),
        )
    ):
        chip = raw.copy()
        brush = ImageDraw.Draw(chip)
        for span in spans:
            points = [tuple(v) for v in (np.asarray(span) - origin) / step]
            brush.line(points, fill="#1f2c27", width=5)
            brush.line(points, fill=charts.pictures.COLOURS["ridge"], width=3)
            for x, y in points:
                if -5 <= x <= w + 5 and -5 <= y <= h + 5:
                    brush.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#ffcc62", outline="#222a28")
        x = 12 + j * (w + 12)
        d.text((x, 12), label, font=font(16, True), fill="#253a31")
        sheet.paste(chip, (x, 42))
    sheet.save(OUT / "cambridge-return.jpg", quality=94, optimize=True)


def photographs(chosen, drawings):
    views = {}
    for area, tile in {(r["panel"], r["tile"]) for r in chosen}:
        with trial.roster.context(area) as key:
            for uid, im, roof, g, ref, _, _ in trial.prior.first.references(key, tile):
                if uid in {r["id"] for r in chosen}:
                    views[uid] = im.copy(), roof, charts.pictures.reference_graph(ref)
                    if uid == trial.CAMBRIDGE:
                        audit = json.loads((OUT / "cambridge-audit.json").read_bytes())
                        misses = [
                            r["reference"]
                            for r in audit["kinds"][NEW]["perRidge"]
                            if r["markedM"] >= 1 and not r["matched"]
                        ]
                        return_detail(im, ref, drawings[uid][NEW], g, misses)
    width, height = charts.W, charts.H
    sheet = Image.new("RGB", (4 * (width + 12) + 12, 85 + len(chosen) * (height + 48)), "#f5f4ef")
    pen = ImageDraw.Draw(sheet)
    pen.text((12, 9), "Roof lines and high points", font=font(23, True), fill="#203b32")
    x = 423
    for kind, color in charts.pictures.COLOURS.items():
        if kind == "apex":
            pen.ellipse((x, 20, x + 9, 29), fill=color, outline="#283c37")
        else:
            pen.line((x, 24, x + 20, 24), fill="#253a34", width=5)
            pen.line((x, 24, x + 20, 24), fill=color, width=3)
        pen.text((x + 26, 13), kind.capitalize(), font=font(15), fill="#253b32")
        x += 126
    for j, t in enumerate(
        ("v40", "v41 automatic", "v41 proposal for review", "Human edit or survey")
    ):
        pen.text((12 + j * (width + 12), 52), t, font=font(18, True), fill="#29483b")
    for i, r in enumerate(chosen):
        k = r["id"]
        im, roof, ref = views[k]
        name = NAMES.get(k, "Survey roof " + k.removeprefix("ID_").split("-")[0])
        y = 81 + i * (height + 48)
        pen.text((12, y), name, font=font(16, True), fill="#203b32")
        details = "   ".join(
            f"{s} {r[BASE][s]['matched']} → {r[NEW][s]['matched']}"
            for s in ("ridge", "apex", "valley")
        )
        pen.text((346, y), "Matches     " + details, font=font(15), fill="#33493d")
        for j, graph in enumerate(
            (drawings[k][BASE], drawings[k][NEW], drawings[k][trial.REVIEW], ref)
        ):
            sheet.paste(charts.crop(im, roof, graph), (12 + j * (width + 12), y + 25))
    sheet.save(OUT / "before-after.jpg", quality=93, optimize=True)
    sheet.crop((0, 0, sheet.width, 81 + 25 + height + 8)).save(
        OUT / "cambridge.jpg", quality=95, optimize=True
    )


def write_csv(scores, drawings):
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "panel",
                "roof",
                "address",
                "model",
                "layout",
                "feature",
                "marked",
                "drawn",
                "matched",
                "missed",
                "extra",
                "unconfirmed",
                "full",
                "covered_m",
                "marked_m",
            ]
        )
        for r in scores:
            for v in trial.VERSIONS:
                for k in KINDS:
                    d = r[v][k]
                    writer.writerow(
                        [
                            r["panel"],
                            r["id"],
                            NAMES.get(r["id"]),
                            v,
                            (drawings[r["id"]]["reviewLayout"] or drawings[r["id"]]["selected"])
                            if v == trial.REVIEW
                            else drawings[r["id"]]["selected"]
                            if v == NEW
                            else BASE,
                            k,
                            d["marked"],
                            d["drawn"],
                            d["matched"],
                            d["marked"] - d["matched"],
                            d.get("contradicted", d.get("extra")),
                            d.get("unconfirmed"),
                            len(d["whole"]) if "whole" in d else None,
                            d.get("coveredM"),
                            d.get("markedM"),
                        ]
                    )


def main():
    trial.verify()
    scores = saved(OUT / "scores.json.gz")
    drawings = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    panels = json.loads((OUT / "comparison.json").read_bytes())
    train = json.loads((OUT / "training.json").read_bytes())
    audit = json.loads((OUT / "cambridge-audit.json").read_bytes())
    eight = json.loads((OUT / "eight-valleys.json").read_bytes())
    cam = next(r for r in scores if r["id"] == trial.CAMBRIDGE)
    fresh = [r for r in scores if r["panel"] == trial.roster.FRESH]

    def difference(r):
        return sum(r[NEW][k]["matched"] - r[BASE][k]["matched"] for k in KINDS)

    ordered = sorted(fresh, key=lambda r: (difference(r), r["id"]))
    photographs([cam, ordered[-1], ordered[0]], drawings)
    write_csv(scores, drawings)
    lens = audit["referenceLengthsM"]
    base, new = [audit["kinds"][v]["material"] for v in (BASE, NEW)]
    rows = [
        "# Cambridge ridge and apex recovery",
        "",
        f"v41 used {len(train['trainingIds'])} separate survey roofs to fit four feature scorers on {train['layouts']:,} layouts. Another {len(train['validationIds'])} roofs calibrated the release rules. Inputs are the native aerial and the original footprint. The model locates opposing eaves, tests intersecting pitched wings, and fits crest ends against the visible end of the roof. A proposed ridge or valley must follow a boundary shared by two faces. Earlier valley proposals compete on their full span. The signed drawings were fixed before scoring the fresh survey.",
        "",
        f"Training also hid earlier crest predictions in {train.get('simulatedMissingCrestExamples', 0):,} feature examples from those same roofs. Calibration contained {train['calibrationRoofsWithFacesButNoCrests']} roofs with multiple faces and no drawn crests. The selected policy recovered {train['best']['restored']} of {train['calibrationLostValleys']} eligible lost valleys in that separate calibration set.",
        "",
        "## 29 Cambridge Road",
        "",
        f"The human edit contains 18 ridge records. Six are {min(x for x in lens if x >= 1):.1f}–{max(lens):.1f} m long. Twelve are {min(lens) * 100:.1f}–{max(x for x in lens if x < 1) * 100:.1f} cm long on the {audit['gsd'] * 100:.1f} cm/pixel aerial. The three apex references come from junctions and endpoints of the edited crest lines. This roof has partial line edits.",
        "",
        f"The model used the long ridge of the main wing and the photographed ends of the shorter gables. Of the six ridges longer than one metre, matches went from **{len(base['matches'])} to {len(new['matches'])}**. Coverage went from {base['coveredM']:.1f} to {new['coveredM']:.1f} of {new['markedM']:.1f} m. Full spans went from {len(base['whole'])} to {len(new['whole'])}.",
        "",
        *feature_table(
            cam_tot := panels["29 Cambridge Road"][BASE],
            cam_after := panels["29 Cambridge Road"][NEW],
        ),
        "",
        f"Faces drawn went from {cam_tot['faces']['drawn']} to {cam_after['faces']['drawn']}. The model drew {cam_after['apex']['drawn']} high points. The distances from the three marked apexes to their nearest predicted apex are "
        + ", ".join(
            "no apex drawn" if v is None else f"{v:.2f} m"
            for v in audit["kinds"][NEW]["nearestDrawnApexM"]
        )
        + ".",
        "",
        f"[Open v41 at 29 Cambridge]({local_viewer(trial.CAMBRIDGE, 'crestrepair')}) · [Open the same aerial in v40]({local_viewer(trial.CAMBRIDGE, 'jointroof')})",
        "",
        "![Cambridge and two independent survey comparisons](before-after.jpg)",
        "",
        "The survey examples show the largest gain and loss in combined matched features on the fresh sheet. Coloured fills show modelled faces. The reference column shows the edited or surveyed folds and high points.",
        "",
        "## Eight valleys lost by v40",
        "",
        f"v41 rematched **{sum(r[NEW]['matched'] for r in eight)} of eight**. Of those eight, {sum(r[NEW]['full'] for r in eight)} meet the full-length test.",
        "",
        "| Survey roof | Valley reference (zero-based) | Marked length | v40 | v41 |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    detail = [
        "### Six ridges longer than one metre",
        "",
        "| Ridge reference | Marked length | Covered in v40 | Covered in v41 | v41 match |",
        "| ---: | ---: | ---: | ---: | --- |",
    ]
    for a, b in zip(audit["kinds"][BASE]["perRidge"], audit["kinds"][NEW]["perRidge"], strict=True):
        if b["markedM"] >= 1.0:
            state = "Full line" if b["full"] else "Matched" if b["matched"] else "Missed"
            detail.append(
                f"| {b['reference']} | {b['markedM']:.2f} m | {a['coveredM']:.2f} m | {b['coveredM']:.2f} m | {state} |"
            )
    best = max(
        audit["unfilteredLayouts"],
        key=lambda v: (len(v["ridgeReferences"]), v["matchedApexes"], v["valleyMatches"]),
    )
    detail.extend(
        [
            "",
            f"Before the model chose a drawing, one layout could match {len(best['ridgeReferences'])} ridge records, {best['matchedApexes']} apexes and {best['valleyMatches']} valleys together. This diagnostic uses the edits after prediction. Only the selected drawing contributes to the results above.",
            "",
        ]
    )
    detail.extend(
        ["![The two remaining ridge spans on the same native aerial](cambridge-return.jpg)", ""]
    )
    i = rows.index("## Eight valleys lost by v40")
    rows[i:i] = detail
    for r in eight:
        result = "Full line" if r[NEW]["full"] else "Matched" if r[NEW]["matched"] else "Missed"
        rows.append(
            f"| {r['roof'].removeprefix('ID_').split('-')[0]} | {r['reference']} | {r['lengthM']:.2f} m | Missed | {result} |"
        )
    for p, name in (
        ("human", "Mooroolbark human edits"),
        (trial.roster.FRESH, "Fresh Swiss survey sheet 1168-14"),
        ("earlier surveys", "Previously evaluated Swiss surveys"),
    ):
        z = panels[p]
        rows.extend(["", f"## {name} ({z['roofs']} roofs)", "", *feature_table(z[BASE], z[NEW])])
        if p == "human":
            rows += [
                "",
                "Unconfirmed predictions in the partial local edits, v40 → v41, were "
                + ", ".join(
                    f"{k} {z[BASE][k]['unconfirmed']} → {z[NEW][k]['unconfirmed']}"
                    for k in ("ridge", "apex", "valley", "hip")
                )
                + ".",
            ]
    rows.extend(
        [
            "",
            "## Complete gable proposals for human review",
            "",
            "The viewer can also show one complete photo-fitted layout when a roof has both short gable returns and long through-ridges, has no incumbent crest, and has support in two directions. The same code chooses the proposal before the reference is opened. The calibrated automatic drawing and human decisions stay separate. The proposal figures below include the automatic drawing on roofs with no separate proposal.",
            "",
            "| Panel | Separate proposals | Ridge matches, automatic → proposal | Apex matches | Valley matches | Confirmed extra ridges / apexes / valleys, automatic → proposal |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for key, title in (
        ("29 Cambridge Road", "29 Cambridge"),
        ("human", "Mooroolbark (6)"),
        (trial.roster.FRESH, "Fresh sheet (96)"),
        ("earlier surveys", "Repeat surveys (691)"),
    ):
        group = [
            r
            for r in scores
            if (
                r["id"] == trial.CAMBRIDGE
                if key == "29 Cambridge Road"
                else r["panel"] not in ("human", trial.roster.FRESH)
                if key == "earlier surveys"
                else r["panel"] == key
            )
        ]
        a, b = [panels[key][v] for v in (NEW, trial.REVIEW)]
        pairs = [f"{a[k]['matched']} → {b[k]['matched']}" for k in ("ridge", "apex", "valley")]
        ex = [
            " / ".join(str(q[k].get("contradicted", "—")) for k in ("ridge", "apex", "valley"))
            for q in (a, b)
        ]
        rows.append(
            f"| {title} | {sum(bool(drawings[r['id']]['reviewLayout']) for r in group)} | "
            + " | ".join([*pairs, " → ".join(ex)])
            + " |"
        )
    rows.extend(
        [
            "",
            f"[Inspect the full Cambridge proposal]({local_viewer(trial.CAMBRIDGE, 'crestproposal')})",
        ]
    )
    a, b = [panels["all"][v]["structure"] for v in (BASE, NEW)]
    rows += [
        "",
        "## Geometry and scoring",
        "",
        f"Across {panels['all']['roofs']} roofs the number of classified folds without two adjoining faces went from {a['withoutTwoFaces']} to {b['withoutTwoFaces']}. Detached apexes went from {a['detachedApexes']} to {b['detachedApexes']}. Total overlapping face area went from {a['overlapM2']:.3f} to {b['overlapM2']:.3f} m². Total footprint disagreement went from {a['layoutGapM2']:.3f} to {b['layoutGapM2']:.3f} m².",
        "",
        "Matches use the existing one-to-one scorer. Lines must have the same type, be within 10° and 0.50 m, and cover at least half of each other. Full lines require 90% mutual coverage. Covered metres include partial spans. Apexes match within 0.50 m. Face matches require at least 50% intersection over union. Unmarked local predictions on partially edited roofs are counted separately from confirmed false positives. The six local roofs and the eight historical valleys are monitored cases. The 96 new roofs were reserved on a separate Swiss survey sheet and never entered model fitting or calibration.",
        "",
        "[Per-roof results](per-roof.csv) · [All panel scores](comparison.json) · [Cambridge reference audit](cambridge-audit.json) · [Eight valley records](eight-valleys.json) · [Training and calibration](training.json) · [Paired drawing seal](drawing-seal.json) · [Survey imagery and source checksums](source.json)",
        "",
    ]
    p = panels[trial.roster.FRESH]
    a, b = p[BASE], p[NEW]
    old, new = [panels["earlier surveys"][v]["valley"] for v in (BASE, NEW)]
    rows += [
        "## Release decision",
        "",
        f"v41 is an opt-in trial. On the fresh sheet, ridge coverage grew from {a['ridge']['coveredM']:.1f} to {b['ridge']['coveredM']:.1f} m. Confirmed extra ridges grew from {a['ridge']['contradicted']} to {b['ridge']['contradicted']}, extra apexes from {a['apex']['contradicted']} to {b['apex']['contradicted']}, and extra valleys from {a['valley']['contradicted']} to {b['valley']['contradicted']}. On the 691 repeat surveys, {new['matched'] - old['matched']} additional valley matches came with {new['contradicted'] - old['contradicted']} additional false valleys.",
        "",
        "The next training set needs separate examples of angled short returns and of seams that resemble a valley between two roof faces. At Cambridge, the two 3.4 m ridge marks are still missed as individual spans. Five of the eight restored survey valleys still need longer continuous endpoints.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(rows))


if __name__ == "__main__":
    main()
