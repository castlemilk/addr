"""Compare the paired valley drawings on original photographs and publish the measured limitations."""

import json

from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_valley_face_cuts as run
from . import report_roof_plane_network as pictures
from .prepare_parallel_folds import saved

OUT = run.OUT
LABELS = {
    "human": "Mooroolbark human edits",
    run.roster.PANEL: "New Swiss survey sheet",
    run.last.parent.EXTRA: "Previous Swiss check (96)",
    run.last.parent.roster.FRESH: "Previous Swiss check (347)",
}


def figure(scored, locations):
    draws = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    fixed = [
        r
        for r in scored
        if r["panel"] == "human"
        and locations[r["id"]]["address"] in ("7 Greenville Street", "29 Cambridge Road")
    ]
    fresh = [r for r in scored if r["panel"] == run.roster.PANEL]

    def change(r):
        a, b = (r[v]["valley"] for v in (run.BASE, run.NEW))
        return (
            b["matched"] - a["matched"],
            b["coveredM"] - a["coveredM"],
            b["contradicted"] - a["contradicted"],
        )

    best = max(fresh, key=lambda r: (*change(r)[:2], r[run.NEW]["valley"]["marked"]))
    worst = max(
        (r for r in fresh if r != best),
        key=lambda r: (change(r)[2], -change(r)[0], r[run.NEW]["valley"]["missed"]),
    )
    chosen = sorted(
        fixed, key=lambda r: 0 if locations[r["id"]]["address"].startswith("7 ") else 1
    ) + [best, worst]
    photos = {}
    for area, t in sorted({(r["panel"], r["tile"]) for r in chosen}):
        with run.roster.context(area) as a:
            for uid, im, roof, _, refs, _, _ in run.first.references(a, t):
                if uid in {r["id"] for r in chosen}:
                    d = draws[uid]
                    photos[uid] = [
                        pictures.crop(im, roof, v, width=235, height=151)
                        for v in (
                            None,
                            d[run.OLD],
                            d[run.BASE],
                            d[run.NEW],
                            pictures.reference_graph(refs),
                        )
                    ]
    width, height = 235, 151
    stride, margin = height + 49, 16
    canvas = Image.new(
        "RGB", (5 * (width + 4) + 2 * margin - 4, 78 + stride * len(chosen) + 26), "#102129"
    )
    pen = ImageDraw.Draw(canvas)

    def label(x, y, txt, size, colour="#f2f6f5", bold=False):
        pen.text((x, y), txt, font=pictures.font(size, bold), fill=colour)

    label(margin, 9, "Do the valleys reach the right roof junction?", 24, bold=True)
    for i, title in enumerate(
        (
            "Original aerial",
            "Earlier aerial (v37)",
            "Connected faces (v38.2)",
            "Corner model (v39)",
            "Human edit / survey",
        )
    ):
        label(margin + i * (width + 4), 50, title, 14, "#ebf5f4", True)
    for i, r in enumerate(chosen):
        y = 77 + i * stride
        uid = r["id"]
        name = locations[uid]["address"] if uid in locations else "Swiss survey · " + uid
        a, b = (r[v]["valley"] for v in (run.BASE, run.NEW))
        desc = f"{name}     •     {a['matched']} → {b['matched']} of {b['marked']} marked valleys"
        if r["complete"]:
            desc += f"     •     {a['contradicted']} → {b['contradicted']} false"
        else:
            desc += f"     •     {a['unconfirmed']} → {b['unconfirmed']} awaiting review"
        label(margin, y, desc, 15, bold=True)
        for c, im in enumerate(photos[uid]):
            canvas.paste(im, (margin + c * (width + 4), y + 25))
    x = margin
    for kind in ("valley", "ridge", "hip", "apex"):
        pen.line(
            (x, canvas.height - 20, x + 17, canvas.height - 20),
            fill=pictures.COLOURS[kind],
            width=4,
        )
        label(x + 23, canvas.height - 28, kind.capitalize(), 13)
        x += 85
    label(
        x + 10, canvas.height - 28, "Swiss aerials and survey geometry © swisstopo", 12, "#b9c9ce"
    )
    canvas.save(OUT / "before-after.jpg", quality=93)
    return [r["id"] for r in chosen]


def write():
    scores = saved(OUT / "scores.json.gz")
    previous = json.loads((run.last.OUT / "examples.json").read_bytes())["local"]
    locations = {
        r["id"]: dict(
            id=r["id"], address=r["address"], viewer=pictures.local_viewer(r["id"], "facevalleys")
        )
        for r in previous
    }
    atomic_json(
        OUT / "examples.json",
        dict(local=list(locations.values()), pictured=figure(scores, locations)),
    )
    m = json.loads((OUT / "comparison.json").read_bytes())
    tr = json.loads((OUT / "training.json").read_bytes())
    md = [
        "# Learning valleys from roof corners and junctions",
        "",
        f"The aerial-only trial learned from {tr['training']['marks']} surveyed valley endpoint pairs on {tr['training']['roofs']} fitting roofs. The {tr['validation']['roofs']} calibration roofs selected the operating point. The drawings were frozen on {sum(r['roofs'] for r in m.values())} other buildings before scoring. Of these, {m[run.roster.PANEL]['roofs']} came from three tiles on a previously unused Swiss survey sheet. The other buildings are repeat comparisons.",
        "",
        "The model first looks for a known join, an optical fold or a roof corner that supports the valley. It can divide one face along its full width or end a valley at a three-way junction. Where two arms close the face, those arms stay available for inspection until their fold type can be supported. The new valley must belong to two faces. The original photograph is the only imagery input. The Swiss 3D survey supplies independent reference measurements.",
        "",
        "![Original photographs and paired predictions](before-after.jpg)",
        "",
        "## Valleys",
        "",
        "| Roofs | Model | Matched / marked | Missed | Confirmed false | Awaiting review | Full lines | Marked length covered |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in run.PANELS:
        for v in run.VERSIONS:
            d = m[a][v]["valley"]
            md.append(
                f"| {LABELS[a]} | {v} | {d['matched']} / {d['marked']} | {d['missed']} | {d['contradicted']} | {d['unconfirmed']} | {d['full']} | {d['coveredM']:.1f} / {d['markedM']:.1f} m |"
            )
    md += [
        "",
        "## Mooroolbark human edits",
        "",
        "| Roof | Matched, v37 → v38.2 → v39 | Full valleys | Metres covered | Confirmed false | Awaiting review | Missing v38.2 marks with a candidate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(
        (r for r in scores if r["panel"] == "human"), key=lambda r: locations[r["id"]]["address"]
    ):
        loc = locations[r["id"]]
        vals = [r[v]["valley"] for v in run.VERSIONS]

        def flow(key, vals=vals):
            return " → ".join(
                str(len(d[key]))
                if key == "whole"
                else f"{d[key]:.1f}"
                if key == "coveredM"
                else str(d[key])
                for d in vals
            )

        md.append(
            f"| [{loc['address']}]({loc['viewer']}) | {flow('matched')} / {vals[0]['marked']} | {flow('whole')} | {flow('coveredM')} | {flow('contradicted')} | {flow('unconfirmed')} | {r['audit']['withCandidate']} / {r['audit']['previousMisses']} |"
        )
    md += [
        "",
        "## How often the model proposes the missing line",
        "",
        "| Roofs | Previous misses | Geometrically matching candidate | Full candidate | Lines selected | Marks gained / lost | Correct faces, v38.2 → v39 | Ridges covered, v38.2 → v39 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in run.PANELS:
        s = m[a]
        q = s["audit"]
        b, c = s[run.BASE], s[run.NEW]
        md.append(
            f"| {LABELS[a]} | {q['previousMisses']} | {q['withCandidate']} | {q['withFullCandidate']} | {q['selected']} | {s['gained']} / {s['lost']} | {b['faces']['matched']} → {c['faces']['matched']} / {c['faces']['marked']} | {b['ridge']['coveredM']:.1f} → {c['ridge']['coveredM']:.1f} m |"
        )
    md += [
        "",
        "## Validation and interpretation",
        "",
        f"The first edge-to-edge model gained one validation match at a cost of five false lines. A straight transverse junction gained two at a cost of five. The final corner-aware model gained {tr['delta'][0]:.0f} matches, added {tr['delta'][1]:.0f} false lines, changed full valleys by {tr['delta'][2]:+.0f} and changed length covered by {tr['delta'][3]:+.1f} m. Its validation precision requirement was at least two gains, at most 1.5 extra false lines per gain, and preservation of previous matches and full-line counts. The validation result was {'a pass' if tr['passesValidationGate'] else 'below that requirement'}. The scene exposes this version as an optional comparison.",
        "",
        f"The fitting code adds endpoint shifts and short spans on fitting roofs only. It used {tr['training']['trainingPerturbations']:,} additional labelled spans. The candidate and accuracy counts on validation and evaluation use exclusively automatic proposals. The two fitted heads score the valley and both endpoints. Confidence settings were chosen exclusively on validation.",
        "",
        "A full valley covers at least 90% in both directions within 0.5 m. Length includes partial coverage. A correctly closed face overlaps its reference by at least 50% in a one-to-one match. The local reference includes partially annotated roofs. Extra local lines awaiting a verdict have their own column. The older 1,171 height-assisted test drawings have no paired aerial-only baseline in this comparison.",
        "",
        "The per-roof table also includes hips, ridges and apexes. All v39 published lines must have two adjacent faces over at least 99% of their length, within 2.5 cm. Original ridge endpoints and apexes are checked when the drawings are frozen.",
        "",
        "[Photographs and survey provenance](source.json) · [Training, thresholds and splits](training.json) · [Edge-to-edge validation](edge-to-edge-validation.json) · [Straight-junction validation](straight-junction-validation.json) · [Frozen drawings](drawing-seal.json) · [Per-roof comparison](per-roof.csv) · [All scores](comparison.json)",
    ]
    if (OUT / "quality" / "README.md").exists():
        md.extend(
            [
                "",
                "The follow-up model checks which valley labels to keep on the connected roof faces. [Comparison and additional 66-roof confirmation](quality/README.md)",
            ]
        )
    (OUT / "README.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    run.first.old.run.train.dev.init()
    write()
