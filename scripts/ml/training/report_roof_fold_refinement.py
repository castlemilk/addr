"""Publish the Cambridge junction checks alongside paired, geographically separate roof results."""

import csv
import gzip
import json

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_roof_fold_release as test
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_junction_completion import COLORS, aggregate
from .report_roof_structure import font

OUT = test.trial.OUT
TARGET = test.trial.v45.TARGET
LIVE = "http://127.0.0.1:3008/scenes?scene=house-30296&status=all&frame=all&lots=all&object=0ead4a2d63f58042&layer=model&valleys=foldrefinement"
BEFORE, AFTER = test.VERSIONS[:2]


def investigate(row, score):
    check = (
        ("Upper short crest", "ridge", 5),
        ("Upper return", "ridge", 3),
        ("Upper return", "valley", 0),
        ("Upper junction link", "ridge", 1),
        ("Upper junction link", "ridge", 4),
        ("Upper junction link", "hip", 1),
        ("Right-hand outlet", "valley", 2),
    )
    with test.trial.roster.area("human") as key:
        for uid, im, _roof, g, refs, _, _ in test.trial.reference.references(key, row["tile"]):
            if uid != TARGET:
                continue
            items = []
            for loc, kind, i in check:
                p = np.array(refs[kind][i])
                items.append(
                    dict(
                        location=loc,
                        kind=kind,
                        index=i,
                        lengthM=float(np.linalg.norm(p[1] - p[0]) * g),
                        before=i in score[BEFORE][kind]["matches"],
                        after=i in score[AFTER][kind]["matches"],
                    )
                )
            tip = np.array(refs["valley"][2])[0]
            right = {}
            for name in (BEFORE, AFTER):
                paths = [
                    np.asarray(q["points"]) for q in row[name]["lines"] if q["kind"] == "valley"
                ]
                right[name] = float(min(np.linalg.norm(p - tip, axis=1).min() for p in paths) * g)
            threshold = float(
                np.linalg.norm(np.asarray(refs["ridge"][3])[0] - refs["valley"][0][0]) * g
            )
            figure(im, refs, row)
            return dict(checked=items, rightEndpointErrorM=right, nearEndsApartM=threshold, gsd=g)
    raise ValueError("Missing source aerial")


def figure(im, refs, row):
    width, height, gap = 296, 214, 12
    page = Image.new("RGB", (4 * width + 5 * gap, 2 * height + 188), "#f7f5ef")
    pen = ImageDraw.Draw(page)
    ink = "#21332d"
    pen.text(
        (gap, 9), "24 Cambridge Road · junction and valley checks", font=font(23, True), fill=ink
    )
    x = gap
    for kind, c in COLORS.items():
        pen.line([(x, 51), (x + 23, 51)], fill="#34443a", width=6)
        pen.line([(x, 51), (x + 23, 51)], fill=c, width=3)
        pen.text((x + 30, 41), kind.capitalize(), font=font(15), fill=ink)
        x += 110
    for j, label in enumerate(("Original aerial", "v45", "v46.1", "Saved human edits")):
        pen.text((gap + j * (width + gap), 65), label, font=font(17, True), fill=ink)
    for idx, (label, bounds) in enumerate(
        (("Upper junction", [116, 175, 147, 208]), ("Right-hand eave", [165, 222, 207, 259]))
    ):
        y = 116 + idx * (height + 38)
        pen.text((gap, y - 24), label, font=font(15, True), fill=ink)
        src, origin, scale = crop(im, bounds, (width, height))
        for j in range(4):
            pic = src.copy()
            brush = ImageDraw.Draw(pic)
            for kind, c in COLORS.items():
                paths = (
                    refs[kind]
                    if j == 3
                    else [
                        q["points"]
                        for q in row[(BEFORE, AFTER)[j - 1]]["lines"]
                        if q["kind"] == kind
                    ]
                    if j in (1, 2)
                    else []
                )
                for q in paths:
                    points = [tuple(p) for p in (np.asarray(q) - origin) / scale]
                    brush.line(points, fill="#243532", width=4)
                    brush.line(points, fill=c, width=2)
            page.paste(pic, (gap + j * (width + gap), y))
    page.save(OUT / "24-cambridge-junctions.jpg", quality=95, subsampling=0)


def independent_examples(rows, drawings):
    """Illustrate the largest clean measured gain and the largest optical coverage loss."""
    scores = [r for r in rows if r["panel"] == test.confirm.AREA]
    examples = []
    width, height, gap = 280, 206, 12
    paper = Image.new("RGB", (4 * width + 5 * gap, 2 * (height + 77) + 106), "#f7f5ef")
    ink = "#21332d"
    pen = ImageDraw.Draw(paper)
    pen.text((gap, 10), "Two roofs from the independent survey", font=font(23, True), fill=ink)
    for i, (kind, color) in enumerate(COLORS.items()):
        x = gap + i * 110
        pen.line([(x, 53), (x + 24, 53)], fill="#263b33", width=6)
        pen.line([(x, 53), (x + 24, 53)], fill=color, width=3)
        pen.text((x + 30, 43), kind.capitalize(), font=font(15), fill=ink)
    for i, label in enumerate(("Original aerial", "v45", "v46.1", "Survey reference")):
        pen.text((gap + i * (width + gap), 71), label, font=font(16, True), fill=ink)
    reader = test.trial.reference.references
    versions = [test.VERSIONS[2:], test.VERSIONS[:2]]
    for idx, (before, after) in enumerate(versions):
        options = []
        for score in scores:
            a, b = (aggregate([score], v)["all"] for v in (before, after))
            if idx == 0 and (b["missed"] >= a["missed"] or b["false"] > a["false"]):
                continue
            options.append((b["coveredM"] - a["coveredM"], score["id"], score, a, b))
        _, uid, score, a, b = (max if idx == 0 else min)(options, key=lambda item: item[:2])
        r = drawings[uid]
        source = "Aerial and laser heights" if idx == 0 else "Aerial only"
        short_id = uid.removeprefix("ID_").split("-")[0]
        y = 119 + idx * (height + 77)
        pen.text((gap, y - 22), f"{source}  ·  {short_id}", font=font(16, True), fill=ink)
        caption = (
            f"Misses {a['missed']} → {b['missed']}     False lines {a['false']} → {b['false']}     "
            f"Marked length covered {a['coveredM']:.2f} → {b['coveredM']:.2f} m"
        )
        with test.confirm.sheet(), test.trial.roster.area(score["panel"]) as key:
            for ref_uid, im, roof, g, refs, complete, _ in reader(key, score["tile"]):
                if ref_uid != uid:
                    continue
                if (
                    not complete
                    or test.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]
                ):
                    raise ValueError("Survey illustration differs from the frozen roof")
                bounds = np.asarray(roof.bounds) + np.array([-1, -1, 1, 1]) * 1.1 / g
                base, origin, scale = crop(im, bounds, (width, height))
                for col, version in enumerate((None, before, after, "survey")):
                    pic = base.copy()
                    brush = ImageDraw.Draw(pic)
                    for kind, color in COLORS.items():
                        if version is None:
                            continue
                        paths = (
                            refs[kind]
                            if version == "survey"
                            else [q["points"] for q in r[version]["lines"] if q["kind"] == kind]
                        )
                        for path in paths:
                            points = [tuple(p) for p in (np.asarray(path) - origin) / scale]
                            brush.line(points, fill="#26352f", width=5)
                            brush.line(points, fill=color, width=3)
                    paper.paste(pic, (gap + col * (width + gap), y))
                break
            else:
                raise ValueError("Missing original for a fresh-roof illustration")
        pen.text((gap, y + height + 6), caption, font=font(15), fill=ink)
        examples.append(dict(id=uid, tile=score["tile"], input=source, before=a, after=b))
    pen.text(
        (gap, paper.height - 23), "Imagery and survey geometry © swisstopo", font=font(13), fill=ink
    )
    paper.save(OUT / "fresh-roofs.jpg", quality=95, subsampling=0)
    return examples


def main():
    rows = saved(test.OUT / "scores.json.gz")
    target = next(r for r in rows if r["id"] == TARGET)
    drawings = saved(test.OUT / "drawings.json.gz")
    by = {r["id"]: r for r in drawings}
    check = investigate(by[TARGET], target)
    groups = {
        "24 Cambridge Road": [target],
        "Mooroolbark human edits": [r for r in rows if r["panel"] == "human"],
        "Initial 192 survey roofs": [r for r in rows if r["panel"] in test.trial.roster.PANELS],
        "Independent 96 survey roofs": [r for r in rows if r["panel"] == test.confirm.AREA],
        "Earlier 1459 survey roofs": [
            r
            for r in rows
            if r["panel"] not in ("human", test.confirm.AREA, *test.trial.roster.PANELS)
        ],
    }
    report = {}
    for group, subset in groups.items():
        out = dict(roofs=len(subset))
        for before, after in zip(test.VERSIONS[::2], test.VERSIONS[1::2], strict=True):
            for v in (before, after):
                out[v] = aggregate(subset, v)
            changed = [r for r in subset if by[r["id"]][before] != by[r["id"]][after]]

            def delta(r, k, before=before, after=after):
                return sum(r[after][c][k] - r[before][c][k] for c in COLORS)

            out[after]["changedRoofs"] = len(changed)
            out[after]["roofsWithFewerMisses"] = sum(delta(r, "missed") < 0 for r in changed)
            out[after]["roofsWithMoreMisses"] = sum(delta(r, "missed") > 0 for r in changed)
        report[group] = out
    examples = independent_examples(rows, by)
    atomic_json(
        OUT / "comparison.json", dict(groups=report, cambridge=check, independentExamples=examples)
    )
    with gzip.open(OUT / "per-roof.csv.gz", "wt", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "id",
                "group",
                "version",
                "kind",
                "marked",
                "missed",
                "false",
                "unconfirmed",
                "full",
                "coveredM",
                "markedM",
            ]
        )
        for r in rows:
            for v in test.VERSIONS:
                for k in COLORS:
                    w = r[v][k]
                    writer.writerow(
                        [
                            r["id"],
                            r["panel"],
                            v,
                            k,
                            *[
                                w[s]
                                for s in (
                                    "marked",
                                    "missed",
                                    "false",
                                    "unconfirmed",
                                    "full",
                                    "coveredM",
                                    "markedM",
                                )
                            ],
                        ]
                    )
    lines = [
        "# Roof junctions and upper eaves",
        "",
        f"[Open 24 Cambridge Road in Scenes]({LIVE})",
        "",
        "![Original source, previous model, updated prediction and human edits](24-cambridge-junctions.jpg)",
        "",
        "## Seven targeted checks",
        "",
        "| Feature | Marked length | v45 | v46.1 |",
        "|---|---:|---|---|",
    ]
    for q in check["checked"]:
        lines.append(
            f"| {q['location']} ({q['kind']}) | {q['lengthM']:.2f} m | {'Matched' if q['before'] else 'Missed'} | {'Matched' if q['after'] else 'Missed'} |"
        )
    err = check["rightEndpointErrorM"]
    lines += [
        "",
        f"The valley ends at the photographed edge of the upper roof. Its endpoint error fell from {err[BEFORE]:.2f} to {err[AFTER]:.2f} m. The lower strip is a separate face inside the mapped building outline. The short upper ridge follows the bearing supported by its two adjoining hips.",
        "",
        f"The marked inner ridge and valley share one endpoint and their far endpoints are {check['nearEndsApartM']:.2f} m apart. That is about {check['nearEndsApartM'] / check['gsd']:.1f} native pixels at {check['gsd'] * 100:.1f} cm per pixel. Both roles and the three shortest connecting marks still need human review with better source evidence.",
        "",
        "## Misses, false positives and marked length covered",
        "",
        "| Dataset and input | Drawings changed | Misses v45 → v46.1 | False positives v45 → v46.1 | Full lines v45 → v46.1 | Covered length v45 → v46.1 | Marked length |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, out in report.items():
        for i, (before, after) in enumerate(
            zip(test.VERSIONS[::2], test.VERSIONS[1::2], strict=True)
        ):
            if i and group in ("24 Cambridge Road", "Mooroolbark human edits"):
                continue
            a, b = out[before]["all"], out[after]["all"]
            lines.append(
                f"| {group}, {'aerial + laser heights' if i else 'aerial only'} | {out[after]['changedRoofs']} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['full']} → {b['full']} | {a['coveredM']:.2f} → {b['coveredM']:.2f} m | {a['markedM']:.2f} m |"
            )
    tr = json.loads((OUT / "training.json").read_bytes())
    lines += [
        "",
        "## Two roofs on the independent sheet",
        "",
        "The upper row shows the largest gain in covered length among height-assisted roofs with fewer misses and no increase in false positives. The lower row shows the largest loss of aerial-only coverage. Both examples were selected after scoring.",
        "",
        "![Original, v45, v46.1 and surveyed lines on two independent roofs](fresh-roofs.jpg)",
        "",
        "## Evaluation design",
        "",
        f"Training used {len(tr['trainingIds'])} surveyed buildings and calibration used {len(tr['calibrationIds'])} different buildings. The Cambridge human marks and all evaluated roofs were excluded from both sets. Native cross-sections train fold types and alignment, and registered laser heights supply independent slope evidence where available.",
        "",
        "The first 192 Swiss roofs on two sheets were fresh for v46. They were replayed for v46.1 after the aerial duplicate check was added. The third sheet of 96 roofs was reserved before refining that check and stayed independent through the final comparison. All three sheets use registered swisstopo imagery, footprints and survey references. Source files, roof IDs, final weights and drawings are bound by the two drawing seals.",
        "",
        "A line match uses the existing one-to-one distance, direction and overlap checks. Covered length is measured within 0.5 m of a same-role aligned line. Full lines require at least 90% overlap in both directions. Each stroke must border its two roof faces, and their union must cover the building. Unmatched strokes on complete surveys count as false positives. On the partial Mooroolbark edits only a conflicting marked type establishes a false positive.",
        "",
        "[All measurements](comparison.json) · [Per-roof results](per-roof.csv.gz) · [v46 drawing seal](first-drawing-seal.json) · [Final drawing seal](aerial-release/first-drawing-seal.json) · [Training data counts](training.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
