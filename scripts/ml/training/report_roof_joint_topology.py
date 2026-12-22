"""Produce a paired, inspectable comparison of the connected roof drawings."""

import csv
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_roof_joint_topology as run
from . import report_roof_plane_network as pictures
from .prepare_parallel_folds import saved
from .report_missing_valleys import NAMES, local_viewer
from .report_roof_structure import font

OUT, BASE, FACE, NEW = run.OUT, *run.VERSIONS
PANELS = (
    ("human", "Mooroolbark human edits"),
    (run.roster.FRESH, "New Swiss roofs"),
    ("previous surveyed", "Earlier Swiss roofs"),
)
KINDS = ("apex", "ridge", "hip", "valley", "faces")
PALETTE = [
    (46, 148, 182),
    (197, 137, 46),
    (105, 177, 105),
    (160, 116, 201),
    (207, 116, 107),
    (81, 174, 167),
]
W, H = 318, 201


def crop(photo, roof, g):
    low, high = np.array(roof.bounds).reshape(2, 2)
    step = max((high - low) / (np.array([W, H]) - 20))
    origin = 0.5 * (low + high - np.array([W, H]) * step)
    im = photo.transform(
        (W, H),
        Image.Transform.AFFINE,
        (step, 0, origin[0], 0, step, origin[1]),
        resample=Image.Resampling.BICUBIC,
    ).convert("RGB")
    if g is None:
        return im

    def points(x):
        return [tuple(p) for p in (np.asarray(x) - origin) / step]

    for i, face in enumerate(g.get("roofFaces", [])):
        mask = Image.new("L", (W, H))
        pen = ImageDraw.Draw(mask)
        pen.polygon(points(face["ring"]), fill=86)
        for hole in face["holes"]:
            pen.polygon(points(hole), fill=0)
        im.paste(PALETTE[i % len(PALETTE)], (0, 0, W, H), mask)
    pen = ImageDraw.Draw(im)
    for face in g.get("roofFaces", []):
        for ring in [face["ring"], *face["holes"]]:
            p = points(ring)
            pen.line([*p, p[0]], fill="#e2e1d3", width=1)
    for line in g["lines"]:
        a = points(line["points"])
        pen.line(a, fill="#293236", width=4)
        pen.line(a, fill=pictures.COLOURS[line["kind"]], width=2)
    for apex in g["apexes"]:
        x, y = points([apex["point"]])[0]
        pen.ellipse(
            (x - 3.3, y - 3.3, x + 3.3, y + 3.3),
            fill=pictures.COLOURS["apex"],
            outline="#302914",
            width=1,
        )
    return im


def feature_table(a, b):
    lines = [
        "| Feature | Reference | Matches | Misses | Confirmed extra | Full lines | Length covered |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in KINDS:
        x, y = a[k], b[k]

        def pair(key, before=x, after=y):
            return f"{before[key]} → {after[key]}"

        if k == "faces":
            miss = f"{x['marked'] - x['matched']} → {y['marked'] - y['matched']}"
            extra = pair("extra") if "extra" in x else "—"
        else:
            miss = pair("missed")
            extra = pair("contradicted")
        length = (
            f"{x['coveredM']:.1f} → {y['coveredM']:.1f} / {x['markedM']:.1f} m"
            if "coveredM" in x
            else "—"
        )
        whole = pair("full") if "full" in x else "—"
        lines.append(
            f"| {k.capitalize()} | {x['marked']} | {pair('matched')} | {miss} | {extra} | {whole} | {length} |"
        )
    return lines


def illustrations(scores, by_id):
    local = [r for r in scores if r["panel"] == "human"]
    chosen = [
        next(r for r in local if NAMES[r["id"]] == name)
        for name in ("7 Greenville Street", "29 Cambridge Road")
    ]
    fresh = [
        r
        for r in scores
        if r["panel"] == run.roster.FRESH and by_id[r["id"]]["selected"][NEW] != "previous"
    ]

    def delta(r):
        return sum(r[NEW][k]["matched"] - r[BASE][k]["matched"] for k in KINDS)

    if fresh:
        ordered = sorted(fresh, key=lambda r: (delta(r), r["id"]))
        for r in (ordered[-1], ordered[0]):
            if r not in chosen:
                chosen.append(r)
    rows = {}
    for area, t in {(r["panel"], r["tile"]) for r in chosen}:
        with run.roster.context(area) as key:
            for uid, im, roof, _, refs, _, _ in run.first.references(key, t):
                if any(r["id"] == uid for r in chosen):
                    rows[uid] = (im.copy(), roof, pictures.reference_graph(refs))
    sheet = Image.new("RGB", (4 * (W + 10) + 12, 104 + (H + 52) * len(chosen)), "#f4f4ed")
    pen = ImageDraw.Draw(sheet)
    pen.text((12, 10), "Apexes, folds and roof faces", font=font(26, True), fill="#1b3831")
    pen.text(
        (12, 47),
        "Tints show predicted faces. Pale edges include boundaries awaiting a fold type.",
        font=font(15),
        fill="#254139",
    )
    x = 778
    for k, col in pictures.COLOURS.items():
        if k == "apex":
            pen.ellipse((x, 22, x + 9, 31), fill=col, outline="#34423a")
        else:
            pen.line((x, 26, x + 20, 26), fill="#36433e", width=5)
            pen.line((x, 26, x + 20, 26), fill=col, width=3)
        pen.text((x + 27, 16), k.capitalize(), font=font(16), fill="#263b34")
        x += 120
    for i, title in enumerate(
        ("Original aerial", "v39.1", "v40 connected model", "Human or survey lines")
    ):
        pen.text((12 + (W + 10) * i, 78), title, font=font(17, True), fill="#26443b")
    examples = []
    for i, r in enumerate(chosen):
        uid = r["id"]
        im, roof, ref = rows[uid]
        name = (
            NAMES[uid]
            if r["panel"] == "human"
            else "Swiss survey roof " + uid.removeprefix("ID_").split("-")[0]
        )
        label = " · ".join(f"{k} {r[BASE][k]['matched']} → {r[NEW][k]['matched']}" for k in KINDS)
        y = 104 + i * (H + 52)
        pen.text((12, y + 1), name, font=font(17, True), fill="#203c32")
        pen.text((376, y + 1), "Matched  " + label, font=font(15), fill="#324c40")
        for j, g in enumerate((None, by_id[uid][BASE], by_id[uid][NEW], ref)):
            sheet.paste(crop(im, roof, g), (12 + j * (W + 10), y + 27))
        examples.append(
            dict(
                id=uid,
                label=name,
                chosen=by_id[uid]["selected"][NEW],
                matches={k: [r[BASE][k]["matched"], r[NEW][k]["matched"]] for k in KINDS},
            )
        )
    sheet.save(OUT / "before-after.jpg", quality=91, optimize=True)
    atomic_json(
        OUT / "examples.json",
        dict(
            examples=examples,
            local=[
                dict(
                    id=r["id"],
                    address=NAMES[r["id"]],
                    before=local_viewer(r["id"], "facequality"),
                    viewer=local_viewer(r["id"], "jointroof"),
                )
                for r in local
            ],
        ),
    )


def main():
    run.verify()
    c = json.loads((OUT / "comparison.json").read_bytes())
    pitch = json.loads((OUT / "pitch.json").read_bytes())
    fit = json.loads((OUT / "training.json").read_bytes())
    by_id = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    scores = saved(OUT / "scores.json.gz")
    illustrations(scores, by_id)
    columns = [
        "panel",
        "roof",
        "address",
        "version",
        "selected",
        "feature",
        "marked",
        "matched",
        "missed",
        "extra",
        "unconfirmed",
        "full",
        "coveredM",
        "markedM",
    ]
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in scores:
            for v in run.VERSIONS:
                for k in KINDS:
                    d = r[v][k]
                    w.writerow(
                        dict(
                            panel=r["panel"],
                            roof=r["id"],
                            address=NAMES.get(r["id"]),
                            version=v,
                            selected=by_id[r["id"]]["selected"][v],
                            feature=k,
                            marked=d["marked"],
                            matched=d["matched"],
                            missed=d["marked"] - d["matched"],
                            extra=d.get("contradicted", d.get("extra")),
                            unconfirmed=d.get("unconfirmed"),
                            full=len(d["whole"]) if "whole" in d else "",
                            coveredM=d.get("coveredM"),
                            markedM=d.get("markedM"),
                        )
                    )
    groups = defaultdict(Counter)
    for row in by_id.values():
        groups[row["panel"]][row["selected"][NEW]] += 1
    lines = [
        "# Connected roof faces, fold lines and apexes",
        "",
        "v40 selects a complete roof drawing from the aerial and the supplied footprint. Every candidate is scored for its faces, ridges, hips, valleys and apexes. Adjoining planes agree in height along continuous edges. Their cross-slopes distinguish a crest from a valley, and the slope along a crest helps identify a hip. A high point needs crest and face support. A persistent height jump can represent a roof step. The model can keep the earlier layout and still estimate its face pitches.",
        "",
        f"The heads learned from {len(fit['trainingIds'])} roofs and {fit['layouts']:,} candidate layouts. Another {len(fit['validationIds'])} roofs set the selection thresholds. All three drawings were frozen on the same aerials before scoring. The 96 new buildings occupy four previously unused 1 km tiles from the same Swiss survey region. The other 595 Swiss buildings are a repeat comparison. Six Mooroolbark roofs have human line edits. All evaluation buildings are distinct from fitting and calibration.",
        "",
        "![Identical aerials with both drawings and the reference](before-after.jpg)",
        "",
        "The examples include two named local roofs and the largest gain and loss in total matched features among changed layouts on the new tiles. The right column shows the reference fold lines and high points. Local reference faces are regions enclosed by human lines and the footprint. Local apex references are derived from human crest junctions. Unmarked predictions on partially edited roofs can remain unconfirmed.",
        "",
    ]
    for key, label in PANELS:
        group = c[key]
        lines.extend(
            [f"## {label} ({group['roofs']})", "", *feature_table(group[BASE], group[NEW]), ""]
        )
        if key == "human":
            lines.extend(
                [
                    "Unconfirmed local predictions in v40 include "
                    + ", ".join(
                        f"{group[NEW][k]['unconfirmed']} {k}"
                        for k in ("ridge", "hip", "valley", "apex")
                    )
                    + ".",
                    "",
                ]
            )
    lines.extend(
        [
            "## Does joint selection help?",
            "",
            "The face-only comparison uses the same candidate roofs, geometry, trained heads and selection margin. It chooses a layout using the face score alone. Counts below are matched features on the 96 new buildings.",
            "",
            "| Selection | Faces | Ridges | Hips | Valleys | Apexes | All faces correct on a roof |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    fresh = c[run.roster.FRESH]
    for v in run.VERSIONS:
        z = fresh[v]
        lines.append(
            f"| {v} | "
            + " | ".join(str(z[k]["matched"]) for k in ("faces", "ridge", "hip", "valley", "apex"))
            + f" | {z['faces']['allAt50']} |"
        )
    lines.extend(
        [
            "",
            "Face matches require at least 50% intersection over union and a unique reference face. At 75% overlap the new tile results were "
            + f"{fresh[BASE]['faces']['at75']} → {fresh[NEW]['faces']['at75']} faces. Apexes match within 0.50 m. The existing line scorer measures type, position and direction, full spans and covered length separately.",
            "",
            "## Pitch and geometric consistency",
            "",
            f"The fresh survey covers {pitch['surveyedM2']:,.0f} m² of roof for the pitch check. The intersection where both models report a pitch covers {pitch['commonM2']:,.0f} m².",
            "",
            "| Model | Surveyed roof area with a pitch estimate | Mean absolute error there | Mean absolute error on common area |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for v, q in pitch["policies"].items():
        lines.append(
            f"| {v} | {q['coveragePct']:.1f}% | {q['meanAbsErrorDeg']:.2f}° | {q['commonMeanAbsErrorDeg']:.2f}° |"
        )
    a, b = [c["all"][v]["structure"] for v in (BASE, NEW)]
    lines.extend(
        [
            "",
            f"Across {len(scores)} roofs the v40 drawing has {b['lines']:,} classified folds and {b['withoutTwoFaces']} folds without two adjoining faces ({a['withoutTwoFaces']} before). Apexes more than 3 cm from a crest endpoint went from {a['detachedApexes']} to {b['detachedApexes']}. Total footprint disagreement was {a['layoutGapM2']:.3f} → {b['layoutGapM2']:.3f} m². Total overlapping face area was {a['overlapM2']:.3f} → {b['overlapM2']:.3f} m².",
            "",
            f"On the 96 new roofs v40 selected an alternative layout on {96 - groups[run.roster.FRESH]['previous']} roofs. Local pitches are aerial estimates. A higher match count in one feature can coincide with losing a real feature elsewhere on the same roof.",
            "",
            "The [per-roof scores](per-roof.csv), [full comparison](comparison.json), [six local viewer links](examples.json), [pitch measurements](pitch.json), [training record](training.json) and [drawing seal](drawing-seal.json) accompany this trial. Select **Connected roof faces, folds and apexes (v40 trial)** in Scenes.",
            "",
        ]
    )
    audit_file = OUT / "valley-audit.json"
    if audit_file.exists():
        audit = json.loads(audit_file.read_bytes())
        t = audit["training"]
        lines.extend(
            [
                "## Lost valleys and training examples",
                "",
                f"Of the eight lost valley matches on repeat survey roofs, {audit['losses'].get('no single matching face boundary', 0)} lacked a single matching face boundary and {audit['losses'].get('boundary present without matching fold type', 0)} retained a matching face boundary without its valley label. See the [individual reference lines](valley-audit.json).",
                "",
                f"The separate [training examples](training-repairs.json.gz) contain {t['repairRoofs']} fitting roofs. On {t['roofsWithUnresolvedValleys']} roofs every single candidate layout misses at least one surveyed valley. On {t['roofsWithConflictingAlternatives']} roofs, {t['conflictingAlternatives']} alternatives gain a face or an apex match, or add false hips, while losing a true valley. These are priorities for valley candidate generation and training the layout selector.",
                "",
            ]
        )
    (OUT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
