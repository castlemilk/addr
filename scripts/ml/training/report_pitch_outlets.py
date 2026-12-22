"""Report the pictured roof, actual edits and survey accuracy without mixing their evidence."""

import csv
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point

from ..scene_training import atomic_json
from . import evaluate_pitch_outlets as run
from .prepare_parallel_folds import saved
from .report_aerial_valley_branches import COLORS, PLAIN, aggregate, crop, font

OUT = run.OUT
OLD, NEW, STUDY = run.BEFORE, run.AFTER, run.STUDY
TARGET = "a1622e674e939083"


def summary(rows):
    return dict(roofs=len(rows), **{v: aggregate(rows, v) for v in run.VERSIONS})


def photo(target, drawing, row):
    local = run.old.provenance()[target]["ref"]
    for uid, im, roof, g, ref, _, _ in run.old.prior.original.base.trial.reference.references(
        "human", row["tile"]
    ):
        if uid != target:
            continue
        w, h = 318, 242
        gap = 14
        head = 67
        stride = h + 62
        paper = Image.new("RGB", (w * 3 + gap * 4, head + 2 * stride + gap), "#f7f5ee")
        ink = "#21382e"
        text = ImageDraw.Draw(paper)
        text.text((gap, 7), "The stepped roof in Mooroolbark", font=font(24, True), fill=ink)
        for i, (kind, colour) in enumerate(COLORS.items()):
            left = gap + i * 94
            text.line((left, 51, left + 21, 51), fill=ink, width=6)
            text.line((left, 51, left + 21, 51), fill=colour, width=3)
            text.text((left + 25, 41), kind.capitalize(), font=font(15), fill=ink)
        bounds = np.array(roof.bounds) + np.array([-1, -1, 1, 1]) * 1.0 / g
        image, origin, scale = crop(im, bounds, (w, h))

        def graph_lines(version):
            return {
                k: [q["points"] for q in drawing[version]["lines"] if q["kind"] == k]
                for k in COLORS
            }

        def stat(version):
            m = row[version]
            return f"{m['valley']['matched']}/5 valleys · {m['faces']['matched']}/14 regions"

        panels = [
            ("Original aerial", {}, f"{g * 100:.1f} cm per original pixel", False),
            ("v49.1", graph_lines(OLD), stat(OLD), False),
            ("v50.1 automatic", graph_lines(NEW), stat(NEW), False),
            ("v50.1 pitched layout for review", graph_lines(STUDY), stat(STUDY), False),
            ("Saved drawing", ref, "Ring marks the misplaced valley", True),
            (
                "Four edited hip segments",
                local["edited"],
                "The pitched layout matches two of these",
                False,
            ),
        ]
        for i, (title, lines, note, missing) in enumerate(panels):
            x = gap + (i % 3) * (gap + w)
            y = head + (i // 3) * stride
            text.text((x, y), title, font=font(16, True), fill=ink)
            panel = image.copy()
            pen = ImageDraw.Draw(panel)
            for kind, color in COLORS.items():
                for path in lines.get(kind, []):
                    pix = [tuple(a) for a in (np.asarray(path) - origin) / scale]
                    pen.line(pix, fill=ink, width=5 if kind == "valley" else 3)
                    pen.line(pix, fill=color, width=3 if kind == "valley" else 1)
            if missing:
                for j, pts in enumerate(ref["valley"]):
                    if j in row[STUDY]["valley"]["matches"]:
                        continue
                    mx, my = (np.asarray(pts).mean(0) - origin) / scale
                    pen.ellipse((mx - 14, my - 14, mx + 14, my + 14), outline="#ffd478", width=3)
            paper.paste(panel, (x, y + 23))
            text.text((x, y + h + 27), note, font=font(14), fill=ink)
        paper.save(OUT / "mooroolbark-outlet.jpg", quality=95, subsampling=0)
        residual = []
        for j, ends in enumerate(ref["valley"]):
            if j in row[STUDY]["valley"]["matches"]:
                continue
            mark = np.array(ends)
            options = [
                np.linalg.norm(mark - aligned, axis=1) * g
                for line in graph_lines(STUDY)["valley"]
                for aligned in (line, line[::-1])
            ]
            gap = min(options, key=np.sum)
            eave = int(np.argmin([roof.boundary.distance(Point(p)) for p in mark]))
            residual.append(
                dict(mark=j, eaveOffsetM=float(gap[eave]), junctionOffsetM=float(gap[1 - eave]))
            )
        return residual
    raise ValueError(target)


def main():
    rows = saved(OUT / "scores.json.gz")
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if len(rows) != seal["roofs"] or run.model.DIGEST(OUT / "drawings.json.gz") != seal["drawings"]:
        raise ValueError("Missing sealed drawings")
    drawings = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    local = [r for r in rows if r["panel"] == "human"]
    target = next(r for r in local if r["id"] == TARGET)
    fresh = [r for r in rows if r["panel"] == run.geo.KEY]
    first = [r for r in rows if r["panel"] == run.old.roster.KEY]
    original = [r for r in rows if r["panel"] == run.old.prior.original.REPLAY]
    previous = [
        r
        for r in rows
        if r["panel"]
        not in ("human", run.geo.KEY, run.old.roster.KEY, run.old.prior.original.REPLAY)
    ]
    survey = fresh + first + original + previous
    strata = {
        "Mooroolbark saved drawings": local,
        "Final unseen survey": fresh,
        "Simple roofs in final survey": [r for r in fresh if r["group"] in PLAIN],
        "First survey, replay for v50.1": first,
        "Original 23-valley test": original,
        "Previous four survey areas": previous,
        "All surveyed roofs": survey,
    }
    summ = {k: summary(v) for k, v in strata.items()}
    edit = {}
    for group in ("edited", "inherited"):
        edit[group] = {
            v: {
                k: {
                    m: sum(r["localSource"][group][v][k][m] for r in local)
                    for m in ("marked", "matched", "missed", "false", "coveredM", "markedM")
                }
                for k in COLORS
            }
            for v in run.VERSIONS
        }
    names = {
        r["id"]: r
        for r in json.loads((OUT.parent / "roof-plane-network-v38/examples.json").read_bytes())[
            "local"
        ]
    }
    base = names[TARGET]["viewer"]
    viewer = base.replace("valleys=roofgeometry", "valleys=connectedpitches")
    review = base.replace("valleys=roofgeometry", "valleys=pitchstudy")
    residual = photo(TARGET, drawings[TARGET], target)
    data = dict(
        groups=summ,
        localEvidence=edit,
        target=target,
        unmatchedEndpoints=residual,
        localRoofs={names[r["id"]]["address"]: summary([r]) for r in local},
        actions=dict(Counter(q["action"] for r in rows for q in r["actions"])),
        fresh=seal["fresh"],
        roofs=seal["roofs"],
    )
    atomic_json(OUT / "comparison.json", data)
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Roof",
                "Set",
                "Address",
                "Referenced shape",
                "Version",
                "Marked valleys",
                "Missed valleys",
                "False valleys",
                "Unconfirmed valleys",
                "Full valleys",
                "Covered valley m",
                "Marked valley m",
                "Matched hips",
                "Matched ridges",
                "Matched faces",
                "Reference faces",
                "Drawn faces",
                "Edited hip matches",
                "Edited valley matches",
            ]
        )
        for r in rows:
            for v in run.VERSIONS:
                s = r[v]
                q = s["valley"]
                e = r.get("localSource", {}).get("edited", {}).get(v, {})
                w.writerow(
                    [
                        r["id"],
                        r["panel"],
                        names.get(r["id"], {}).get("address", ""),
                        r["group"],
                        v,
                        *[q[m] for m in ("marked", "missed", "false", "unconfirmed", "full")],
                        round(q["coveredM"], 3),
                        round(q["markedM"], 3),
                        s["hip"]["matched"],
                        s["ridge"]["matched"],
                        s["faces"]["matched"],
                        s["faces"]["marked"],
                        s["faces"]["drawn"],
                        e.get("hip", {}).get("matched", ""),
                        e.get("valley", {}).get("matched", ""),
                    ]
                )

    def pair(group, kind, metric):
        a, b = [summ[group][v][kind][metric] for v in (OLD, NEW)]
        return f"{a:.2f} → {b:.2f}" if metric.endswith("M") else f"{a} → {b}"

    lines = [
        "# Shared valley outlets and pitched roof faces",
        "",
        "The automatic model resolves competing lines that start at one eave and tests whether a replacement layout preserves the length of existing valleys. The optional pitched layout traces hips, ridges and valleys as a connected set of faces. An interior junction moves towards a photograph seam when at least two different crease directions support the shift.",
        "",
        f"[Open the automatic drawing]({viewer}) · [Inspect the pitched layout]({review})",
        "",
        "![Original aerial, model versions and the four edited hips](mooroolbark-outlet.jpg)",
        "",
        "## The pictured roof",
        "",
        f"Both v49.1 valleys drained to the same eave corner. v50.1 retains the line that matches the saved drawing and merges the narrow face between the alternatives. At the upper-left return, circled in the saved drawing, the pitched layout starts at the marked eave but places the interior junction {residual[0]['junctionOffsetM']:.2f} m from the saved point.",
        "",
        "| Drawing | Saved valleys matched | Full valley lines | Marked valley length | Matched regions | Edited hips matched | Saved apexes matched |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in (OLD, NEW, STUDY):
        s = target[v]
        vv = s["valley"]
        fs = s["faces"]
        ap = s["apex"]
        hips = target["localSource"]["edited"][v]["hip"]
        lines.append(
            f"| {v} | {vv['matched']}/{vv['marked']} | {vv['full']} | {vv['coveredM']:.2f}/{vv['markedM']:.2f} m | {fs['matched']}/{fs['marked']} | {hips['matched']}/{hips['marked']} | {ap['matched']}/{ap['marked']} |"
        )
    lines.extend(
        [
            "",
            "The pictured review is unchecked. Four hip segments differ from its initial drawing. Its five valley marks and all four ridge marks are identical to the initial machine drawing. Agreement with the 14 regions measures agreement with the partition implied by saved lines. Each matched region has at least 50% overlap. The separate surveyed roofs provide the independent accuracy check.",
            "",
            "## Automatic results against v49.1",
            "",
            "| Roofs | Count | Missed valleys | False valleys | Marked length covered (m) | Full valleys | Matched regions |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, group in strata.items():
        lines.append(
            f"| {k} | {len(group)} | {pair(k, 'valley', 'missed')} | {pair(k, 'valley', 'false')} | {pair(k, 'valley', 'coveredM')} | {pair(k, 'valley', 'full')} | {pair(k, 'faces', 'matched')} |"
        )
    lines.extend(
        [
            "",
            "The fully detailed pitched layout is a review option. On the final fresh survey it produced "
            f"{summ['Final unseen survey'][STUDY]['valley']['false']} false valleys, including {summ['Simple roofs in final survey'][STUDY]['valley']['false']} on {len(strata['Simple roofs in final survey'])} simple roofs. Both previews are optional in Scenes.",
            "",
            "## Where the local labels came from",
            "",
            "Each saved line was compared with the same review’s initial drawing using its role and both endpoints in metres, allowing reversed order and 0.1 mm coordinate rounding. Of 22 saved local valleys, 14 changed or were added and eight were inherited. Five of the six saved drawings are unchecked. Only conflicts with labelled lines count as false positives in partial local reviews.",
            "",
            "| Local marks | Count | Matched by v49.1 | Matched automatically by v50.1 | Matched by the pitched study |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tag in ("edited", "inherited"):
        for k in COLORS:
            lines.append(
                f"| {tag.capitalize()} {k} | {edit[tag][OLD][k]['marked']} | {edit[tag][OLD][k]['matched']} | {edit[tag][NEW][k]['matched']} | {edit[tag][STUDY][k]['matched']} |"
            )
    lines.extend(
        [
            "",
            "## How the test was run",
            "",
            "The first trial ranked connected face layouts on 700 development roofs and trained its branch selector on 1,160 development roofs. The two stages share some buildings. A separate set of 290 buildings selected the policies. The final outlet model trained on 5,204 perturbed directions and lengths over real survey photographs. Its 1,014 calibration pairs selected the outlet comparison rule. Only the original aerial and registered outline reach the model at inference.",
            "",
            "The first 96-roof survey caught a line that was scored as a false positive yet covered part of a real valley. The v50.1 selector recovered that length and gave the same valley results as v49.1 on a second independent 96-roof survey. Each paired drawing was frozen before scoring. No evaluation building was used in training or calibration. The original 23-valley test and earlier survey sets are replays.",
            "",
            "Covered length credits the marked portions within 0.5 m of the predicted role. A short overlap can contribute metres without matching the entire reference. Full lines require 90% mutual coverage. False positives on the complete survey use all unmatched predictions.",
            "",
            "[Per-roof scores](per-roof.csv) · [All measurements](comparison.json) · [Frozen drawings](drawing-seal.json) · [Outlet training](training.json) · [Original imagery and survey](source.json) · [Previous layout training](../connected-pitches-v50/training.json) · [Branch training](../connected-pitches-v50/branch-training.json)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
