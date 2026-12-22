"""Photo examples, per-building comparisons and the local missing-valley audit."""

import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_valley_face_quality as run
from . import report_roof_plane_network as pictures
from . import report_valley_face_cuts as parent
from .fit_valley_edge_routes import agreement
from .prepare_parallel_folds import saved

OUT = run.OUT
OLD, BASE, CUT, FINAL = run.VERSIONS
LABELS = {**parent.LABELS, run.roster.PANEL: "Additional 66 confirmation roofs"}


def local_audit(rows, locations):
    stored = {
        r["id"]: r for r in saved(run.before.OUT / "drawings.json.gz") if r["panel"] == "human"
    }
    scores = {r["id"]: r for r in rows if r["panel"] == "human"}
    output = []
    for uid, _, _, g, refs, _, _ in run.before.first.references("human", "Mooroolbark"):
        d, r = stored[uid], scores[uid]
        opts = d["options"]
        p = np.asarray([q["points"] for q in opts]).reshape(-1, 2, 2) * g
        marks = np.asarray(refs["valley"]).reshape(-1, 2, 2)
        covered = agreement(marks * g, p)
        for i, pts in enumerate(marks):
            if i in r[FINAL]["valley"]["matches"]:
                continue
            possible = np.flatnonzero(covered[i] >= 0.5)
            output.append(
                dict(
                    id=uid,
                    address=locations[uid]["address"],
                    mark=i,
                    endpoints=pts.tolist(),
                    recoveredByEarlierAerial=i in r[OLD]["valley"]["matches"],
                    alreadyDrawnByCornerModel=i in r[CUT]["valley"]["matches"],
                    eligibleGeometry=[
                        {**opts[j], "coveredShare": round(float(covered[i, j]), 3)}
                        for j in possible
                    ],
                )
            )
    atomic_json(OUT / "mooroolbark-misses.json", output)
    return output


def illustrations(rows, locations):
    by_id = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    new = [r for r in rows if r["panel"] == run.roster.PANEL]
    fixed = [
        r
        for r in rows
        if r["panel"] == "human"
        and locations[r["id"]]["address"] in ("7 Greenville Street", "29 Cambridge Road")
    ]

    def extra_removed(r):
        return r[CUT]["valley"]["contradicted"] - r[FINAL]["valley"]["contradicted"]

    best = max(new, key=lambda r: (extra_removed(r), r[FINAL]["valley"]["matched"]))
    other = max(
        (r for r in new if r != best),
        key=lambda r: (
            r[FINAL]["valley"]["missed"] - r[CUT]["valley"]["missed"],
            r[CUT]["valley"]["coveredM"] - r[FINAL]["valley"]["coveredM"],
            r[FINAL]["valley"]["missed"],
        ),
    )
    chosen = sorted(fixed, key=lambda r: 0 if locations[r["id"]]["address"].startswith("7 ") else 1)
    gains = [
        r
        for r in rows
        if r["panel"] not in ("human", run.roster.PANEL)
        and r[FINAL]["valley"]["matched"] > r[BASE]["valley"]["matched"]
    ]
    if gains:
        chosen.append(
            max(gains, key=lambda r: r[FINAL]["valley"]["coveredM"] - r[BASE]["valley"]["coveredM"])
        )
    chosen.extend([best, other])
    lookup = {}
    for area, t in {(r["panel"], r["tile"]) for r in chosen}:
        with run.context(area) as a:
            for uid, im, roof, _, refs, _, _ in run.before.first.references(a, t):
                if uid not in {r["id"] for r in chosen}:
                    continue
                d = by_id[uid]

                # Isolate valleys so a reader can see an omitted or deferred line.
                def valleys(g):
                    return {"lines": [q for q in g["lines"] if q["kind"] == "valley"], "apexes": []}

                graphs = [
                    None,
                    *[valleys(d[v]) for v in (OLD, BASE, FINAL)],
                    valleys(pictures.reference_graph(refs)),
                ]
                lookup[uid] = [pictures.crop(im, roof, q, width=235, height=152) for q in graphs]
    w, h, pad = 235, 152, 15
    sheet = Image.new("RGB", (5 * (w + 4) + 2 * pad - 4, 94 + (h + 40) * len(chosen)), "#14252b")
    draw = ImageDraw.Draw(sheet)

    def label(x, y, t, size, bold=False, colour="#eef5f3"):
        draw.text((x, y), t, font=pictures.font(size, bold), fill=colour)

    label(pad, 8, "Which valleys did the models draw?", 24, True)
    for i, title in enumerate(
        (
            "Original aerial",
            "Earlier aerial · v37",
            "Connected faces · v38.2",
            "Checked valleys · v39.1",
            "Human edit / survey",
        )
    ):
        label(pad + i * (w + 4), 45, title, 14, True)
    for i, r in enumerate(chosen):
        uid = r["id"]
        y = 70 + i * (h + 40)
        name = (
            locations[uid]["address"]
            if uid in locations
            else (
                "Swiss confirmation" if r["panel"] == run.roster.PANEL else "Previous Swiss check"
            )
            + " · "
            + uid
        )
        a, b = (r[v]["valley"] for v in (BASE, FINAL))
        metric = f"{a['matched']} → {b['matched']} of {b['marked']} marked"
        metric += (
            f"   ·   {a['contradicted']} → {b['contradicted']} false"
            if r["complete"]
            else f"   ·   {a['unconfirmed']} → {b['unconfirmed']} awaiting review"
        )
        label(pad, y, name + "     " + metric, 15, True)
        for k, im in enumerate(lookup[uid]):
            sheet.paste(im, (pad + k * (w + 4), y + 22))
    label(
        pad,
        sheet.height - 22,
        "Pink lines show valleys. Swiss aerials and survey geometry © swisstopo.",
        13,
        False,
        "#bfced0",
    )
    sheet.save(OUT / "before-after.jpg", quality=93)
    return [r["id"] for r in chosen]


def write():
    rows = saved(OUT / "scores.json.gz")
    prior = json.loads((run.before.OUT / "examples.json").read_bytes())["local"]
    locations = {
        r["id"]: {**r, "viewer": pictures.local_viewer(r["id"], "facequality")} for r in prior
    }
    ids = illustrations(rows, locations)
    audit = local_audit(rows, locations)
    atomic_json(OUT / "examples.json", dict(local=list(locations.values()), pictured=ids))
    metrics = json.loads((OUT / "comparison.json").read_bytes())
    train = json.loads((OUT / "training.json").read_bytes())
    delta = train["choice"]["delta"]
    md = [
        "# Checking automatically drawn valleys against the aerial",
        "",
        "v39.1 checks the valley label using the original photograph, evidence along both roof faces, the size of those faces and the folds meeting each endpoint. A weak line can go back to an unclassified face boundary. The roof shape and ridge endpoints are preserved. This version builds on the [v39 corner and junction model](../README.md).",
        "",
        f"The classifier learned from {train['trainingValleys']} automatically drawn valley lines on {train['trainingRoofs']} fitting roofs. The survey matched {train['matchedTrainingValleys']} of those lines. Another {train['validationRoofs']} roofs set its threshold. On validation it removed {-delta[1]:.0f} false labels, changed the match count by {delta[0]:+.0f}, the full-line count by {delta[2]:+.0f} and coverage by {delta[3]:+.1f} m.",
        "",
        f"The comparison covers {len(rows)} distinct roofs. The {metrics[run.roster.PANEL]['roofs']} additional roofs come from three previously unused tiles on the same Swiss survey sheet as the 86-roof panel. Their photographs, building identities and predictions were fixed before scoring. All four versions used the same aerial and footprint on each roof. Each result below is a one-to-one comparison with the independent reference.",
        "",
        "![Original photos, three model drawings and the reference](before-after.jpg)",
        "",
        "## Valley accuracy",
        "",
        "| Roofs | Model | Matched / marked | Missed | Confirmed false | Awaiting a verdict | Full valleys | Marked length covered |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in run.PANELS:
        for v in run.VERSIONS:
            s = metrics[a][v]["valley"]
            md.append(
                f"| {LABELS[a]} | {v} | {s['matched']} / {s['marked']} | {s['missed']} | {s['contradicted']} | {s['unconfirmed']} | {s['full']} | {s['coveredM']:.1f} / {s['markedM']:.1f} m |"
            )
    md += [
        "",
        "## Human edits in Mooroolbark",
        "",
        "| Address | Matched valleys, v37 → v38.2 → v39.1 | Full valleys | Confirmed false | Awaiting review | Length covered |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(
        (r for r in rows if r["panel"] == "human"), key=lambda r: locations[r["id"]]["address"]
    ):
        loc = locations[r["id"]]
        vals = [r[v]["valley"] for v in (OLD, BASE, FINAL)]

        def numbers(key, vals=vals):
            return " → ".join(
                str(len(v[key]))
                if key == "whole"
                else f"{v[key]:.1f}"
                if key == "coveredM"
                else str(v[key])
                for v in vals
            )

        md.append(
            f"| [{loc['address']}]({loc['viewer']}) | {numbers('matched')} / {vals[0]['marked']} | {numbers('whole')} | {numbers('contradicted')} | {numbers('unconfirmed')} | {numbers('coveredM')} m |"
        )
    missing = sum(not q["eligibleGeometry"] for q in audit)
    previous = sum(q["recoveredByEarlierAerial"] for q in audit if not q["eligibleGeometry"])
    md += [
        "",
        f"Of the {len(audit)} still-missed human valleys, {missing} had no matching proposal in the frozen v39 corner or junction search. The earlier aerial model had already located {previous} of those {missing}. The [per-mark audit](mooroolbark-misses.json) records both human endpoints and every geometrically matching proposal. These local labels were used only after the drawings were frozen.",
        "",
        "## Faces, ridges and apexes",
        "",
        "| Roofs | Correct faces / marked faces | Covered ridge length | Supported folds / total folds | Matched apexes / marked apexes |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in run.PANELS:
        b = metrics[a][FINAL]
        md.append(
            f"| {LABELS[a]} | {b['faces']['matched']} / {b['faces']['marked']} | {b['ridge']['coveredM']:.1f} m | {b['structure']['lines'] - b['structure']['withoutTwoFaces']} / {b['structure']['lines']} | {b['apex']['matched']} / {b['apex']['marked']} |"
        )
    md += [
        "",
        "Full valleys cover at least 90% of both the prediction and marked line within 0.5 m. Length includes partial coverage. A measured face matches at 50% overlap in a one-to-one comparison. Every recorded ridge, hip, apex and face score is checked against v39 on each building. A missing local human mark is a miss. An extra line on an incomplete edit can still need a human verdict.",
        "",
        "[All scores](comparison.json) · [Per-roof scores](per-roof.csv) · [Frozen predictions](drawing-seal.json) · [Fitting and validation](training.json) · [New aerial and survey sources](source.json)",
    ]
    repairs = OUT / "fitting-face-repairs.json"
    if repairs.exists():
        info = json.loads(repairs.read_bytes())
        md.extend(
            [
                "",
                "## Training cases for the next face-layout change",
                "",
                f"The fitting split contains {info['cases']} surveyed valleys on {info['roofs']} roofs that the earlier aerial model located and the connected face search could not propose. Of those, {info['multipleFaces']} cross more than one predicted face. Each example records the surveyed endpoints, the earlier automatic line and how much of it lies inside each face. This collection excludes all calibration and evaluation roofs. [Training cases](fitting-face-repairs.json.gz) · [Counts and fingerprints](fitting-face-repairs.json)",
            ]
        )
    (OUT / "README.md").write_text("\n".join(md) + "\n")
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "panel",
                "tile",
                "building",
                "version",
                "marked",
                "matched",
                "missed",
                "false",
                "unconfirmed",
                "full",
                "covered metres",
                "marked metres",
            ]
        )
        for r in rows:
            for v in run.VERSIONS:
                s = r[v]["valley"]
                w.writerow(
                    [
                        r["panel"],
                        r["tile"],
                        r["id"],
                        v,
                        *[
                            s[k]
                            for k in ("marked", "matched", "missed", "contradicted", "unconfirmed")
                        ],
                        len(s["whole"]),
                        s["coveredM"],
                        s["markedM"],
                    ]
                )


if __name__ == "__main__":
    run.before.first.old.run.train.dev.init()
    write()
