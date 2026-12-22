"""Publish paired measurements and real before-and-after roof drawings."""

import csv
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_roof_wing_channels as run
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_junction_completion import COLORS, aggregate
from .report_roof_shapes import GROUPS
from .report_roof_structure import font

OUT = run.OUT
FRESH = "Two new survey areas"
REPLAY = "Three previous v47 survey areas"
LOCAL = "Mooroolbark human edits"
LIVE = "http://127.0.0.1:3008/scenes?scene=house-30296&status=all&frame=all&lots=all&object=0ead4a2d63f58042&layer=model&valleys=wingchannels"


def delta(r, mode, kind, metric):
    a, b = run.VERSIONS[mode]
    return r[b][kind][metric] - r[a][kind][metric]


def summary(rows):
    out = dict(roofs=len(rows))
    for old, new in run.VERSIONS:
        out[old] = aggregate(rows, old)
        out[new] = aggregate(rows, new)
        out[new]["changedRoofs"] = sum(bool(r["changes"][new]) for r in rows)
        out[new]["actions"] = dict(Counter(a for r in rows for a in r["changes"][new]))
        out[new]["roofsWithFewerValleyMisses"] = sum(
            r[new]["valley"]["missed"] < r[old]["valley"]["missed"] for r in rows
        )
        out[new]["roofsWithMoreValleyMisses"] = sum(
            r[new]["valley"]["missed"] > r[old]["valley"]["missed"] for r in rows
        )
    return out


def examples(rows):
    selected = []
    seen = set()
    for mode in (0, 1):
        new = run.VERSIONS[mode][1]
        fresh = [
            r
            for r in rows
            if r["panel"] in run.roster.SHEETS and r["changes"][new] and r["id"] not in seen
        ]
        good = [
            r
            for r in fresh
            if delta(r, mode, "valley", "missed") < 0 and delta(r, mode, "valley", "false") <= 0
        ]
        good.sort(key=lambda r: (delta(r, mode, "valley", "coveredM"), r["id"]))
        if good:
            r = good[len(good) // 2]
            selected.append((r, mode, "Recovered a surveyed valley"))
            seen.add(r["id"])
        pruned = [
            r
            for r in fresh
            if r["id"] not in seen
            and delta(r, mode, "valley", "missed") <= 0
            and delta(r, mode, "valley", "false") < 0
        ]
        if pruned and (mode == 0 or not good):
            r = min(pruned, key=lambda r: (delta(r, mode, "valley", "false"), r["id"]))
            selected.append((r, mode, "Removed a false valley"))
            seen.add(r["id"])
    regress = [
        (r, m)
        for r in rows
        if r["panel"] in run.roster.SHEETS and r["id"] not in seen
        for m in (0, 1)
        if delta(r, m, "valley", "missed") > 0 or delta(r, m, "valley", "false") > 0
    ]
    if regress:
        r, m = max(
            regress,
            key=lambda v: (
                delta(*v, "valley", "missed"),
                delta(*v, "valley", "false"),
                -delta(*v, "valley", "coveredM"),
                v[0]["id"],
            ),
        )
        selected.append((r, m, "Valley regression"))
    return selected


def gallery(rows, drawings):
    choices = examples(rows)
    if not choices:
        return []
    w, h, gap = 258, 194, 12
    paper = Image.new("RGB", (4 * w + 5 * gap, 102 + len(choices) * (h + 70) + 21), "#f8f6ef")
    pen = ImageDraw.Draw(paper)
    ink = "#21332d"
    pen.text((gap, 9), "Valleys where roof wings meet", font=font(24, True), fill=ink)
    for j, (name, color) in enumerate(COLORS.items()):
        x = gap + j * 115
        pen.line((x, 51, x + 21, 51), fill=ink, width=6)
        pen.line((x, 51, x + 21, 51), fill=color, width=3)
        pen.text((x + 26, 41), name.capitalize(), font=font(15), fill=ink)
    for j, label in enumerate(("Original aerial", "v47", "v48 trial", "Survey reference")):
        pen.text((gap + j * (w + gap), 67), label, font=font(16, True), fill=ink)
    res = []
    reader = run.base.trial.reference.references
    for i, (r, m, label) in enumerate(choices):
        y = 122 + i * (h + 70)
        before, after = run.VERSIONS[m]
        pen.text(
            (gap, y - 24),
            f"{label}    ·    {'Aerial only' if not m else 'Aerial and laser'}    ·    {r['id'][3:11]}",
            font=font(15, True),
            fill=ink,
        )
        with run.roster.registered(), run.base.roster.area(r["panel"]) as key:
            for uid, im, roof, g, ref, complete, _ in reader(key, r["tile"]):
                if r["id"] != uid:
                    continue
                if not complete:
                    raise ValueError("Expected surveyed example")
                bounds = np.array(roof.bounds) + np.array([-1, -1, 1, 1]) * 1.1 / g
                src, origin, step = crop(im, bounds, (w, h))
                for col, model in enumerate((None, before, after, "ref")):
                    img = src.copy()
                    brush = ImageDraw.Draw(img)
                    if model:
                        for k, color in COLORS.items():
                            paths = (
                                ref[k]
                                if model == "ref"
                                else [
                                    q["points"]
                                    for q in drawings[uid][model]["lines"]
                                    if q["kind"] == k
                                ]
                            )
                            for path in paths:
                                coords = [tuple(q) for q in (np.array(path) - origin) / step]
                                brush.line(coords, fill=ink, width=5 if k == "valley" else 3)
                                brush.line(coords, fill=color, width=3 if k == "valley" else 1)
                    paper.paste(img, (gap + col * (w + gap), y))
                break
            else:
                raise ValueError("Missing evaluation photo")
        a, b = r[before]["valley"], r[after]["valley"]
        pen.text(
            (gap, y + h + 6),
            f"Missed valleys {a['missed']} → {b['missed']}     False valleys {a['false']} → {b['false']}     Surveyed valley length covered {a['coveredM']:.1f} → {b['coveredM']:.1f} m",
            font=font(14),
            fill=ink,
        )
        res.append(dict(id=uid, panel=r["panel"], tile=r["tile"], mode=after, description=label))
    pen.text(
        (gap, paper.height - 23), "Imagery and survey geometry © swisstopo", font=font(13), fill=ink
    )
    paper.save(OUT / "valley-comparison.jpg", quality=94, subsampling=0)
    return res


def table(label, s, mode, k):
    a, b = run.VERSIONS[mode]

    def values(metric):
        v, w = s[a][k][metric], s[b][k][metric]
        return f"{v:,.2f} → {w:,.2f}" if metric.endswith("M") else f"{v:,} → {w:,}"

    return (
        f"| {label} | {s['roofs']} | {s[b]['changedRoofs']} | {s[b][k]['marked']:,} | "
        + " | ".join(values(q) for q in ("missed", "false", "full", "coveredM"))
        + f" | {s[b][k]['markedM']:,.2f} |"
    )


HEADER = [
    "| Roofs and inputs | Roofs | Changed roofs | Marked lines | Missed | False positives | Full lines | Covered (m) | Marked (m) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]


def main():
    rows = saved(OUT / "scores.json.gz")
    drawing = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    lock = json.loads((OUT / "drawing-seal.json").read_bytes())
    if (
        run.model.DIGEST(OUT / "drawings.json.gz") != lock["drawings"]
        or set(drawing) != {r["id"] for r in rows}
        or len(rows) != lock["roofs"]
    ):
        raise ValueError("Unverified drawing or score roster")
    new = [r for r in rows if r["panel"] in run.roster.SHEETS]
    groups = {
        FRESH: new,
        **{s.code: [r for r in new if r["panel"] == a] for a, s in run.roster.SHEETS.items()},
        REPLAY: [r for r in rows if r["panel"] in (*run.base.roster.SHEETS, run.prior.AREA)],
        "Earlier complete surveys": [
            r
            for r in rows
            if r["panel"]
            not in (*run.base.roster.SHEETS, run.prior.AREA, *run.roster.SHEETS, "human")
        ],
        LOCAL: [r for r in rows if r["panel"] == "human"],
        "24 Cambridge Road": [r for r in rows if r["id"] == run.base.trial.v45.TARGET],
    }
    groups = {k: summary(v) for k, v in groups.items()}
    families = {k: summary([r for r in new if r["group"] == k]) for k in GROUPS}
    local_names = {
        q["id"]: q["address"]
        for q in json.loads((OUT.parent / "roof-plane-network-v38" / "examples.json").read_bytes())[
            "local"
        ]
    }
    local = {local_names[r["id"]]: summary([r]) for r in rows if r["panel"] == "human"}
    audit = json.loads((OUT / "missed-valley-audit.json").read_bytes())
    if audit["seal"] != run.model.DIGEST(OUT / "drawing-seal.json"):
        raise ValueError("Unregistered valley audit")
    if len(new) != lock["fresh"] or any(not r["complete"] for r in new):
        raise ValueError("Fresh reference is incomplete")
    examples = gallery(rows, drawing)
    atomic_json(
        OUT / "comparison.json",
        dict(
            groups=groups,
            freshByShape=families,
            localByAddress=local,
            remainingValleys=audit["groups"],
            examples=examples,
        ),
    )
    with (OUT / "per-roof.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "roof",
                "region",
                "survey shape",
                "reference complete",
                "model inputs",
                "role",
                "marked",
                "missed before",
                "missed after",
                "false before",
                "false after",
                "full before",
                "full after",
                "metres before",
                "metres after",
                "decisions",
            ]
        )
        for r in rows:
            for old, new_v in run.VERSIONS:
                if r["panel"] == "human" and new_v == run.MEASURED:
                    continue
                for k in COLORS:
                    a, b = r[old][k], r[new_v][k]
                    w.writerow(
                        [
                            r["id"],
                            r["panel"],
                            r["group"],
                            r["complete"],
                            new_v,
                            k,
                            a["marked"],
                            a["missed"],
                            b["missed"],
                            a["false"],
                            b["false"],
                            a["full"],
                            b["full"],
                            round(a["coveredM"], 3),
                            round(b["coveredM"], 3),
                            ",".join(r["changes"][new_v]),
                        ]
                    )
    fit = json.loads((OUT / "training.json").read_bytes())
    px = json.loads((OUT / "pixel-training.json").read_bytes())
    operating = json.loads((OUT / "operating-points.json").read_bytes())
    lines = [
        "# Valley coverage at roof-wing junctions",
        "",
        f"[Open 24 Cambridge in Scenes]({LIVE})",
        "",
        "Each pair gives v47 first and v48 second. Height-assisted results use the same registered laser surface in both versions.",
    ]
    for k, caption in (("valley", "Valleys"), ("all", "All ridges, hips and valleys")):
        lines += ["", "## " + caption, "", *HEADER]
        for group, s in groups.items():
            for m in (0, 1):
                if group in (LOCAL, "24 Cambridge Road") and m:
                    continue
                lines.append(table(group + (", aerial and laser" if m else ", aerial"), s, m, k))
    lines += [
        "",
        "## Faces and apexes",
        "",
        "| Roofs and inputs | Matched apexes | Marked apexes | Matched faces | Marked faces |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in (FRESH, REPLAY, LOCAL, "24 Cambridge Road"):
        for m in (0, 1) if group in (FRESH, REPLAY) else (0,):
            a, b = run.VERSIONS[m]
            s = groups[group]
            lines.append(
                f"| {group}, {'aerial and laser' if m else 'aerial'} | {s[a]['apex']['matched']} → {s[b]['apex']['matched']} | {s[b]['apex']['marked']} | {s[a]['faces']['matched']} → {s[b]['faces']['matched']} | {s[b]['faces']['marked']} |"
            )
    lines += [
        "",
        "## New survey roofs by shape",
        "",
        "These figures count the surveyed valleys within each roof-shape group.",
        "",
        *HEADER,
    ]
    for group, s in families.items():
        for m in (0, 1):
            lines.append(table(group + (", aerial and laser" if m else ", aerial"), s, m, "valley"))
    lines += ["", "## Local valley checks", "", *HEADER]
    for name, metrics in local.items():
        lines.append(table(name, metrics, 0, "valley"))
    lines += [
        "",
        "## Remaining valley misses",
        "",
        "For each missed reference, this post-scoring check asks whether any raw proposed line could match it geometrically. Proposals can compete for the same reference, and some will fail the face or duplicate check. These counts describe where to investigate next.",
        "",
        "| Group and inputs | Missed valleys | Had a matching proposal | Had no matching proposal |",
        "|---|---:|---:|---:|",
    ]
    for group, modes in audit["groups"].items():
        for key, data in modes.items():
            inputs = "aerial and laser" if key == run.MEASURED else "aerial"
            lines.append(
                f"| {group}, {inputs} | {data['missed']} | {data['withProposal']} | {data['withoutProposal']} |"
            )
    lines += ["", "[Per-roof missed valley audit](missed-valley-audit.json)"]
    if examples:
        lines += [
            "",
            "## Drawings",
            "",
            "The examples are selected from the two new areas after scoring. They include a median valley recovery on improving roofs, roofs with fewer false valleys, and the largest valley regression where present.",
            "",
            "![Valley drawings against the original aerial and survey](valley-comparison.jpg)",
        ]
    lines += [
        "",
        "## Training and measurement",
        "",
        f"The line model was trained on {len(fit['trainingIds'])} distinct roofs. Its operating points were selected on {len(fit['calibrationIds'])} separate roofs. The oriented image classifier used {len(px['trainingIds'])} of the training roofs with labelled patches and selected epoch {px['selectedEpoch']} on {len(px['validationIds'])} other training roofs with patches. Both survey sheets were reserved by footprint before model selection. The evaluation froze all drawing geometry, imagery and model identities before opening their surveyed folds.",
        "",
        "Candidate branches come from inward eave corners, optical line segments, shared roof-face boundaries and intersections between locally fitted laser planes. A new valley can meet the middle of a ridge. The ridge stays one physical line while its adjoining faces change at the junction. Another candidate fits two valleys and one ridge to a projecting gable and tests the three lines together.",
        "",
        "The oriented image classifier reads native RGB and the roof mask across the line and beyond both predicted endpoints. Real valleys, other roof folds, shifted lines and false proposals all contributed training examples. The independent calibration compared this classifier with the geometric and cross-section classifier and tested whether a full gable should replace local edits.",
        "",
    ]
    for m in ("aerial", "measured"):
        policy = operating["policy"][m]
        pct = round(100 * policy["pixels"])
        lines.append(
            f"The {m} operating point gives the oriented image classifier {pct}% of the branch score. "
            + (
                "The whole-gable option passed calibration."
                if policy["gable"] is not None
                else "The whole-gable option stayed experimental on calibration."
            )
        )
        lines.append("")
    lines += [
        "The six Mooroolbark edits are partial. Local false positives count confirmed role conflicts. The Swiss references cover the complete roof. Full lines require at least 90% mutual overlap. Length counts the reference within 0.5 m of a same-role prediction. A physical ridge crossing a face junction keeps its full surveyed length for scoring.",
        "",
        "[Before and after](comparison.json) · [Per-roof measurements](per-roof.csv) · [Per-roof scores](scores.json.gz) · [Frozen drawings](drawing-seal.json) · [Branch training](training.json) · [Optical training](pixel-training.json) · [Calibration](operating-points.json) · [First survey source](wing-west/source.json) · [Second survey source](wing-east/source.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
