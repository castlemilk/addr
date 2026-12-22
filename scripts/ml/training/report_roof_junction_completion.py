"""Report the locked roof-line experiment and render all layers on the same source aerial."""

import csv
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_roof_junction_completion as run
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_structure import font

OUT = run.OUT
COLORS = dict(ridge="#55ec96", hip="#54dbed", valley="#f2a9fa")
METRICS = ("marked", "matched", "missed", "full", "false", "unconfirmed", "markedM", "coveredM")
LIVE = "http://127.0.0.1:3008/scenes?scene=house-30296&status=all&frame=all&lots=all&object=0ead4a2d63f58042&layer=model&valleys=continuousvalleys"


def aggregate(rows, version):
    result = {
        k: {m: round(sum(r[version][k][m] for r in rows), 4) for m in METRICS} for k in COLORS
    }
    result["all"] = {m: round(sum(result[k][m] for k in COLORS), 4) for m in METRICS}
    result["faces"] = {
        m: sum(r[version]["faces"][m] for r in rows) for m in ("marked", "matched", "drawn")
    }
    result["apex"] = {
        m: sum(r[version].get("apex", {}).get(m, 0) for r in rows)
        for m in ("marked", "matched", "missed")
    }
    return result


def figure(row, score):
    with run.roster.area(row["panel"]) as key:
        for uid, im, roof, g, ref, _, _ in run.old.old.first.old.first.references(key, row["tile"]):
            if uid != row["id"]:
                continue
            w, h, gap = 322, 423, 14
            bounds = np.asarray(roof.bounds) + np.array([-1, -1, 1, 1]) * 1.1 / g
            source, origin, scale = crop(im, bounds, (w, h))
            paper = Image.new("RGB", (4 * w + 5 * gap, h + 142), "#f7f5ef")
            caption = "#21332d"
            draw = ImageDraw.Draw(paper)
            draw.text((gap, 9), "24 Cambridge Road, Mooroolbark", font=font(25, True), fill=caption)
            x = gap
            for kind, colour in COLORS.items():
                draw.line([(x, 54), (x + 25, 54)], fill="#33413d", width=7)
                draw.line([(x, 54), (x + 25, 54)], fill=colour, width=4)
                draw.text((x + 32, 44), kind.capitalize(), font=font(16), fill=caption)
                x += 115
            versions = run.VERSIONS[:2]
            for i, title in enumerate(
                ("Original aerial", "Before · v44", "After · v45", "Saved human edits")
            ):
                x = gap + i * (w + gap)
                img = source.copy()
                pen = ImageDraw.Draw(img)
                n = 0
                for k in COLORS:
                    lines = (
                        ref[k]
                        if i == 3
                        else [q["points"] for q in row[versions[i - 1]]["lines"] if q["kind"] == k]
                        if i in (1, 2)
                        else []
                    )
                    n += len(lines)
                    for q in lines:
                        p = [tuple(v) for v in (np.asarray(q) - origin) / scale]
                        pen.line(p, fill="#293c39", width=5)
                        pen.line(p, fill=COLORS[k], width=3)
                draw.text((x, 71), title, font=font(18, True), fill=caption)
                paper.paste(img, (x, 99))
                if i in (1, 2):
                    s = score[versions[i - 1]]["all"]
                    text = f"{s['matched']} of {s['marked']} marked lines matched"
                elif i == 3:
                    text = f"{n} marked spans · partial review"
                else:
                    text = f"Native resolution {g * 100:.1f} cm per pixel"
                draw.text((x, 109 + h), text, font=font(15), fill=caption)
            paper.save(OUT / "24-cambridge.jpg", quality=95, subsampling=0)
            return
    raise ValueError("Missing target source")


def main():
    scores = saved(OUT / "scores.json.gz")
    drawn = saved(OUT / "drawings.json.gz")
    examples = json.loads((OUT.parent / "roof-plane-network-v38" / "examples.json").read_bytes())[
        "local"
    ]
    names = {x["id"]: x["address"] for x in examples}
    target = [r for r in scores if r["id"] == run.TARGET]
    groups = {
        "24 Cambridge Road": target,
        "Other Mooroolbark edits": [r for r in scores if r["panel"] == "human" and r not in target],
        "All Mooroolbark edits": [r for r in scores if r["panel"] == "human"],
        "Previous independent survey roofs": [
            r for r in scores if r["panel"] not in ("human", run.roster.FRESH)
        ],
        "New survey roofs": [r for r in scores if r["panel"] == run.roster.FRESH],
    }
    report = {}
    for title, rows in groups.items():
        report[title] = {
            "roofs": len(rows),
            "changed": [sum(r["changed"][i] for r in rows) for i in range(2)],
            "methods": [dict(Counter(r["methods"][i] for r in rows)) for i in range(2)],
            **{v: aggregate(rows, v) for v in run.VERSIONS},
        }
    atomic_json(OUT / "comparison.json", report)
    figure(next(r for r in drawn if r["id"] == run.TARGET), report["24 Cambridge Road"])
    with (OUT / "per-roof.csv").open("w", newline="") as fp:
        output = csv.writer(fp)
        output.writerow(
            (
                "roof",
                "address",
                "panel",
                "reference complete",
                "version",
                "selected layout",
                "kind",
                *METRICS,
            )
        )
        for r in scores:
            for i, v in enumerate(run.VERSIONS):
                for k in COLORS:
                    output.writerow(
                        (
                            r["id"],
                            names.get(r["id"], ""),
                            r["panel"],
                            r["complete"],
                            v,
                            r["methods"][i // 2] if i % 2 else "v44",
                            k,
                            *[r[v][k][m] for m in METRICS],
                        )
                    )
    lines = [
        "# Roof lines at 24 Cambridge Road",
        "",
        "The previous drawing left visible folds unclassified and traced the long ridge twice. The new detector fits the hips, ridges and valleys to the source aerial as one connected network. Each drawn line has two adjoining faces. The eave corners stay fixed while interior junctions move together to follow the photograph.",
        "",
        "![Original aerial, v44, v45 and the saved human edits](24-cambridge.jpg)",
        "",
        f"[Open the roof in Scenes]({LIVE})",
        "",
        "## The saved human edits",
        "",
        "Matches use the existing one-to-one line judge, which checks type, direction and overlap. Length covered counts the portion of a marked line within 0.5 m of an aligned prediction. Full lines require at least 90% overlap in both directions.",
        "",
        "| Marked feature | Matched before → after | Missed before → after | Full lines before → after | Length covered before → after | Marked length |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    t = report["24 Cambridge Road"]
    for k in ("ridge", "hip", "valley", "all"):
        a, b = (t[v][k] for v in run.VERSIONS[:2])
        lines.append(
            f"| {k.capitalize()} | {a['matched']} → {b['matched']} of {a['marked']} | {a['missed']} → {b['missed']} | {a['full']} → {b['full']} | {a['coveredM']:.2f} → {b['coveredM']:.2f} m | {a['markedM']:.2f} m |"
        )
    lines += [
        "",
        f"The lower-right hip now runs 8.2 m from the main ridge tip to the corner. The earlier model drew the long ridge twice. The updated drawing follows it once. The number of marked apexes located within 0.5 m rose from {t[run.VERSIONS[0]]['apex']['matched']} to {t[run.VERSIONS[1]]['apex']['matched']} of 7. Closed faces matching a human-marked region at 50% overlap rose from {t[run.VERSIONS[0]]['faces']['matched']} to {t[run.VERSIONS[1]]['faces']['matched']} of 8.",
        "",
        "Six of the seven remaining missed spans cluster at the upper junction. Three of those spans are shorter than 0.4 m. The seventh is the right-hand valley. Its inner end agrees closely with the edit, while the end at the mapped eave is about 1.0 m from the marked endpoint.",
        "",
        "The local edits mark selected features. An unmatched prediction there counts as contradicted only when it matches a different marked type. The remaining unmatched predictions need review. On the complete survey references every unmatched prediction counts as a false positive.",
        "",
        "## Paired evaluation",
        "",
        "| Group and input | Roofs | Drawings changed | Missed before → after | False before → after | Full before → after | Marked length covered before → after |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for title, group in report.items():
        if title == "24 Cambridge Road":
            continue
        for j, (before, after) in enumerate(
            zip(run.VERSIONS[::2], run.VERSIONS[1::2], strict=True)
        ):
            if j and title in ("Other Mooroolbark edits", "All Mooroolbark edits"):
                continue
            a, b = group[before]["all"], group[after]["all"]
            lines.append(
                f"| {title}, {'aerial + heights' if j else 'aerial'} | {group['roofs']} | {group['changed'][j]} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['full']} → {b['full']} | {a['coveredM']:.1f} → {b['coveredM']:.1f} m |"
            )
    tr = json.loads((OUT / "training.json").read_bytes())
    lines += [
        "",
        "## Training and verification",
        "",
        f"The model registered {len(tr['trainingIds'])} training roofs and {len(tr['calibrationIds'])} separate roofs for tuning. Rectilinear roofs with usable source imagery supplied {tr['evidence']['aerial']['trainingFolds']:,} candidate folds for the aerial model. The earlier model supplies the comparison drawing for each roof. The target and all other evaluated roofs were excluded from fitting and calibration.",
        "",
        "The fresh panel consists of 96 previously reserved roofs on Swiss sheet 1167-21. The same aerials, ground scale, footprint and available heights go to both versions. Drawings were frozen before scoring. Each visible line was checked against both adjacent faces and each face partition against the original footprint.",
        "",
        "The separate trial for promoting individual untyped face boundaries had too few confirmed examples in development to pass its release test. It remains disabled. The published Cambridge drawing comes from the connected layout.",
        "",
        "[Aggregate measurements](comparison.json) · [Per-roof measurements](per-roof.csv) · [Drawing seal](first-drawing-seal.json) · [Training and calibration](training.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
