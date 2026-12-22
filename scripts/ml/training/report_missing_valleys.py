"""Make aligned before/after aerials and a branch-by-branch evidence report."""

import csv
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import box

from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import evaluate_missing_valleys as experiment
from . import missing_valley_roster as roster
from . import report_valley_edge_routes as prior_report
from .prepare_parallel_folds import saved
from .report_roof_structure import font
from .report_valley_endpoint_drawing import panel

V = experiment.V
WIDE = experiment.WIDE
OUT = roster.OUT
NAMES = prior_report.NAMES


@cache
def local_scenes():
    return {o["id"]: s["id"] for _, s, o, *_ in human_cases(Path("data"))}


def local_viewer(uid, mode):
    return prior_report.url(local_scenes()[uid], uid, mode)


def paired_changes(r):
    a, b = (r[v] for v in V)
    return (
        len(b["whole"]) - len(a["whole"]),
        a["missed"] - b["missed"],
        b["coveredM"] - a["coveredM"],
        b["false"] - a["false"],
    )


def illustrate(
    chosen,
    graphs,
    *,
    versions=V,
    sources=roster.files,
    destination=OUT / "before-after.jpg",
    after_label="v37 additions in green",
):
    w, h = 252, 160
    sheet = Image.new("RGB", (4 * w + 38, 49 + len(chosen) * (h + 65)), "#f6f6ee")
    draw = ImageDraw.Draw(sheet)
    for k, name in enumerate(
        ("Original aerial", versions[0] + " valleys", after_label, "Reference valleys")
    ):
        draw.text((10 + k * (w + 6), 10), name, fill="#1e463e", font=font(17, True))
    for j, (r, note, index) in enumerate(chosen):
        y = 47 + j * (h + 65)
        im, roof, refs, _ = prior_report.source(r, sources)
        graph = graphs[r["panel"], r["id"]]
        x0, y0, x1, y1 = roof.bounds
        if index is not None:
            target = np.array(refs[index])
            cx, cy = target.mean(0)
            side = max(12 / graph["g"], np.linalg.norm(target[1] - target[0]) * 2.25)
            width = min(x1 - x0 + 8, side * w / h)
            height = min(y1 - y0 + 8, side)
            crop = box(cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
        else:
            crop = roof
        tag = NAMES.get(r["id"], "Swiss survey " + str(r["tile"]))
        draw.text((9, y), tag + "  ·  " + note, fill="#193f36", font=font(15, True))
        older = [q["points"] for q in graph[versions[0]]["lines"] if q["kind"] == "valley"]
        for k, (lines, color) in enumerate(
            (([], "#ffffff"), (older, "#ffc36e"), (older, "#bbba9e"), (refs, "#ed9bff"))
        ):
            img = panel(im, crop, lines, color, w, h)
            if k == 2:
                left, top, right, bottom = crop.bounds
                scale = max((right - left + 12) / w, (bottom - top + 12) / h)
                origin = np.array([(left + right - w * scale) / 2, (top + bottom - h * scale) / 2])
                pen = ImageDraw.Draw(img)
                for added in r["changes"]:
                    xy = list(map(tuple, (np.asarray(added["points"]) - origin) / scale))
                    pen.line(xy, fill="#163b34", width=5)
                    pen.line(xy, fill="#47ffb7", width=3)
                    for x, yy in xy:
                        pen.ellipse((x - 2, yy - 2, x + 2, yy + 2), fill="#47ffb7")
            sheet.paste(img, (8 + k * (w + 6), y + 22))
        a, b = (r[v] for v in versions)
        draw.text(
            (9, y + h + 27),
            f"Whole roof   {len(a['whole'])} → {len(b['whole'])} full      {a['coveredM']:.2f} → {b['coveredM']:.2f} m covered      {a['missed']} → {b['missed']} missed      {a['false']} → {b['false']} confirmed false",
            fill="#33564d",
            font=font(13),
        )
    sheet.save(destination, quality=94)


def main():
    doc = roster.old.earlier.read(OUT / "comparison.json")
    panels = doc["panels"]
    outcome = doc["diagnosed"]
    rows = saved(OUT / "scores.json.gz")
    graphs = experiment.drawings()
    scores = {(r["panel"], r["id"]): r for r in rows}
    local = sorted([r for r in rows if r["panel"] == "human"], key=lambda r: NAMES[r["id"]])
    report_local = max(
        local, key=lambda r: (paired_changes(r)[:3], -r[V[1]]["false"], len(r["changes"]))
    )
    if not any(r["changes"] for r in local):
        report_local = next(r for r in local if NAMES[r["id"]].startswith("Unit 4"))
    with (OUT / "diagnosed-outcomes.csv").open() as f:
        branches = list(csv.DictReader(f))

    def wider_row(r):
        return {**r, V[1]: r[WIDE], "changes": graphs[r["panel"], r["id"]]["wideChanges"]}

    wider_local = max(local, key=lambda r: paired_changes(wider_row(r))[:3])
    if paired_changes(wider_row(wider_local))[1] > 0:
        report_local = wider_local
        human = wider_row(wider_local)
        gain = set(human[V[1]]["matches"]) - set(human[V[0]]["matches"])
        chosen = [(human, "wider trial, human edit", min(gain) if gain else None)]
    else:
        chosen = [(report_local, "automatic trial, human edit", None)]
    for key, title in (
        ("absent", "previously had no candidate"),
        ("skipped", "previously skipped"),
    ):
        picks = [
            r
            for r in branches
            if r["group"] == key
            and r["matched"] == "True"
            and r["added_stroke"]
            and r["roof"] not in {a["id"] for a, _, _ in chosen}
        ]
        if not picks:
            wider = [r for r in branches if r["group"] == key and r["wide_matched"] == "True"]
            if wider:
                q = max(
                    wider, key=lambda item: (item["wide_full"] == "True", float(item["metres"]))
                )
                chosen.append(
                    (
                        wider_row(scores["confirmation", q["roof"]]),
                        title + ", wider trial",
                        int(q["reference"]),
                    )
                )
        if picks:
            q = max(
                picks,
                key=lambda r: (
                    r["full"] == "True",
                    paired_changes(scores["confirmation", r["roof"]])[:3],
                    float(r["metres"]),
                ),
            )
            chosen.append((scores["confirmation", q["roof"]], title, int(q["reference"])))
    fresh = [r for r in rows if r["panel"] == "fresh"]
    example = max(fresh, key=lambda r: paired_changes(r)[:3])
    gain_ids = set(example[V[1]]["matches"]) - set(example[V[0]]["matches"])
    chosen.append((example, "fresh roof", min(gain_ids) if gain_ids else None))
    regressions = [r for r in fresh if paired_changes(r)[3] > 0 and r["id"] != example["id"]]
    if regressions:
        false = min(
            regressions,
            key=lambda r: (paired_changes(r)[1], -paired_changes(r)[3], len(r["changes"])),
        )
        chosen.append((false, "fresh false positive", None))
    illustrate(chosen, graphs)
    atomic_json(
        OUT / "examples.json",
        dict(
            examples=[
                dict(roof=r["id"], panel=r["panel"], title=title, reference=i)
                for r, title, i in chosen
            ],
            local=dict(
                id=report_local["id"],
                address=NAMES[report_local["id"]],
                before=local_viewer(report_local["id"], "valleycoverage"),
                viewer=local_viewer(report_local["id"], "missingvalleys"),
                wider=local_viewer(report_local["id"], "missingvalleywide"),
            ),
        ),
    )
    det = roster.old.earlier.read(OUT / "detector-fit.json")
    fit = roster.old.earlier.read(OUT / "ranker-fit.json")
    cal = roster.old.earlier.read(OUT / "final-calibration.json")
    c = cal["selected"]
    ci = doc["fresh95"]

    def row(label, area):
        p = panels[area]
        a, b = (p[v] for v in V)
        return f"| {label} | {a['roofs']} | {a['marked']} | {a['fullValleys']} → {b['fullValleys']} | {a['coveredM']:,.2f} → {b['coveredM']:,.2f} / {a['markedM']:,.2f} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {p['added']} |"

    lines = [
        "# Automatic missing valley branches",
        "",
        "v37 can start a new valley at an interior roof junction or eave. It reads overlapping aerial windows at 24 cm per pixel, predicts each branch centre, orientation and extent, and learns the slope on both sides. An independent model checks the photograph and potential endpoints of new and previously skipped routes. It can add several distinct branches on one roof.",
        "",
        "Each pair reads v36.1 → v37. The diagnosed survey is a replay. A different Swiss sheet supplied the fresh comparison after the weights and acceptance threshold were frozen.",
        "",
        "| Comparison | Roofs | Marked valleys | Full lines | Correctly covered / marked metres | Misses | Confirmed false positives | Entirely new lines |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        row("Mooroolbark human edits", "human"),
        row("Earlier Swiss survey", "confirmation"),
        row("Fresh Swiss survey", "fresh"),
        "",
        f"A full line covers at least 90% in both directions with one stroke. Correct length measures the union of suitably oriented stretches within half a metre. Across the local edits, {panels['human'][V[0]]['unconfirmed']} → {panels['human'][V[1]]['unconfirmed']} additional strokes have no human verdict. The fresh sheet had {panels['fresh']['gains']} newly matched references and {panels['fresh']['losses']} previous matches lost. The paired 95% intervals across its nine aerial tiles are {ci['fullValleys'][0]:+.0f} to {ci['fullValleys'][1]:+.0f} full lines, {ci['coveredM'][0]:+.1f} to {ci['coveredM'][1]:+.1f} m covered, {ci['missed'][0]:+.0f} to {ci['missed'][1]:+.0f} misses and {ci['false'][0]:+.0f} to {ci['false'][1]:+.0f} false positives.",
        "",
        "The wider trial uses a second set of thresholds frozen on the same calibration area. It can be selected in the scene viewer.",
        "",
        "| Wider trial vs v36.1 | Full lines | Correctly covered metres | Misses | Confirmed false positives |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {label} | {p[V[0]]['fullValleys']} → {p[WIDE]['fullValleys']} | {p[V[0]]['coveredM']:.2f} → {p[WIDE]['coveredM']:.2f} | {p[V[0]]['missed']} → {p[WIDE]['missed']} | {p[V[0]]['false']} → {p[WIDE]['false']} |"
            for label, p in (
                ("Mooroolbark human edits", panels["human"]),
                ("Earlier Swiss survey", panels["confirmation"]),
                ("Fresh Swiss survey", panels["fresh"]),
            )
        ],
        "",
        "## The 129 previously missed valley branches",
        "",
        "| v36.1 failure | Marks | New search found a route | Any drawable candidate | Matched in final drawing | Full in final drawing | Matched / full in wider trial |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {title} | {q['total']} | {q['new_search']} | {q['has_candidate']} | {q['matched']} | {q['full']} | {q['wide_matched']} / {q['wide_full']} |"
            for title, q in (
                ("No matching line", outcome["absent"]),
                ("Shortlisted and skipped", outcome["skipped"]),
            )
        ],
        "",
        "The 86 missing routes had a median length of 3.43 m. Both ends lay inside the footprint for 46 of them. The 43 skipped routes had a median length of 4.93 m. Of the 43 previous proposals, 29 overlap an existing fold, three cross one, and eleven were clear to rescore. The branch register records the geometry check, the outcome, and any accepted new stroke for each reference. [Outcome for each of the 129 marks](diagnosed-outcomes.csv) · [Original registered coordinates](diagnosed-branches.json.gz)",
        "",
        "## Mooroolbark edits",
        "",
        "| Roof | Full lines | Covered metres | Misses | Confirmed false | Unconfirmed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in local:
        a, b = (r[v] for v in V)
        lines.append(
            f"| [{NAMES[r['id']]}]({local_viewer(r['id'], 'missingvalleys')}) | {len(a['whole'])} → {len(b['whole'])} | {a['coveredM']:.2f} → {b['coveredM']:.2f} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['unconfirmed']} → {b['unconfirmed']} |"
        )
    lines.extend(
        [
            "",
            "![Aligned original aerials, both model drawings, and marked valleys](before-after.jpg)",
            "",
            "## How this was tested",
            "",
            f"The detector trained from random weights on {det['roofs']:,} roofs and {det['windows']:,} registered image windows. The branch scorer learned from {fit['proposals']:,} proposed lines from {fit['trainingRoofs']:,} different roofs. A further {cal['roofs']} calibration roofs set the operating point. Calibration recovered {c['hits']} valleys with {c['false']} additional false positives and {c['full']} additional full lines. All evaluation roofs were excluded from these three groups. Original aerials and roof outlines are the inputs at prediction time. Surveyed heights teach the detector during training. The human valley edits supplied evaluation only.",
            "",
            "The scene viewer offers v37 as an optional trial. Every earlier line and apex was checked for identical coordinates after inference. Courtyard crossings, doubled strokes and geometry outside the roof are checked before drawing. Swiss aerials and measured roof geometry are © swisstopo. [Fresh data source](fresh-source.json) · [Drawing seal](drawing-seal.json) · [Per-roof comparison](per-roof.csv) · [Metrics and intervals](comparison.json) · [Calibration](final-calibration.json)",
        ]
    )
    if (OUT / "laser" / "comparison.json").is_file():
        lines.extend(
            [
                "",
                "[Height-assisted results on the original misses and another untouched survey sheet](laser/README.md)",
            ]
        )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
