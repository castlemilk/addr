"""Publish the Cambridge ridge comparison, per-roof scores and the valley regression ledger."""

import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from . import evaluate_bend_valley_guard as trial
from .prepare_parallel_folds import saved
from .report_missing_valleys import NAMES, local_viewer
from .report_roof_structure import font

OUT, BASE, NEW = trial.OUT, trial.BASE, trial.NEW
BLUE = "#66e8d9"
GOLD = "#ffcc78"
INK = "#21372e"
PAPER = "#f6f5ef"
PANELS = (
    ("Mooroolbark edits", "Mooroolbark human edits"),
    ("original 691 surveys", "Original survey comparison"),
    ("previous 96 surveys", "Earlier v41 survey set"),
    ("first new 96", "First v42 survey sheet"),
    ("fresh 96 surveys", "Fresh v42.1 survey sheet"),
)


def crop(photo, bounds, size):
    low, high = np.asarray(bounds).reshape(2, 2)
    w, h = size
    scale = max((high - low) / np.asarray(size))
    origin = (low + high - np.array([w, h]) * scale) / 2
    return (
        photo.transform(
            size,
            Image.Transform.AFFINE,
            (scale, 0, origin[0], 0, scale, origin[1]),
            resample=Image.Resampling.BICUBIC,
        ).convert("RGB"),
        origin,
        scale,
    )


def trace(im, origin, scale, lines, color):
    draw = ImageDraw.Draw(im)
    for p in lines:
        points = [tuple(v) for v in (np.array(p) - origin) / scale]
        draw.line(points, fill="#23352d", width=6)
        draw.line(points, fill=color, width=3)
        for x, y in points:
            draw.ellipse(
                (x - 3.2, y - 3.2, x + 3.2, y + 3.2), fill=color, outline="#142b26", width=1
            )


def rendered(drawings, scores):
    local = next(r for r in scores if r["id"] == trial.former.CAMBRIDGE)
    ledger = json.loads((OUT / "eight-valleys.json").read_bytes())
    both = next(
        r
        for r in scores
        if sum(q["roof"] == r["id"] for q in ledger) >= 2
        and len([v for v in drawings[r["id"]][NEW]["lines"] if v["kind"] == "valley"]) == 2
        and drawings[r["id"]]["layout"] == "earlier"
    )
    lost = next(r for r in scores if r["valleyAudit"]["lostReferences"])
    fresh = max(
        (r for r in scores if r["panel"] == trial.roster.FRESH),
        key=lambda r: (
            r[BASE]["valley"]["contradicted"] - r[NEW]["valley"]["contradicted"],
            r[NEW]["valley"]["matched"],
        ),
    )
    selected = [local, both, fresh, lost]
    targets = {r["id"] for r in selected}
    views = {}
    for a, t in {(r["panel"], r["tile"]) for r in selected}:
        with trial.roster.context(a) as key:
            for uid, im, roof, g, ref, _, _ in trial.first.references(key, t):
                if uid in targets:
                    views[uid] = im.copy(), roof, g, ref
    im, _, g, ref = views[local["id"]]
    labelled = np.asarray(ref["ridge"])[[3, 4]]
    bounds = np.r_[labelled.min(axis=(0, 1)) - 1.45 / g, labelled.max(axis=(0, 1)) + 1.45 / g]
    w, h, pad = 255, 219, 12
    raw, o, z = crop(im, bounds, (w, h))
    sheet = Image.new("RGB", (4 * (w + pad) + pad, h + 77), PAPER)
    pen = ImageDraw.Draw(sheet)
    pen.text((pad, 9), "29 Cambridge Road  ·  the short return", fill=INK, font=font(21, True))
    graph = drawings[local["id"]]
    for j, (label, parts, col) in enumerate(
        [
            ("Original aerial", [], BLUE),
            (
                "v41  ·  one straight ridge",
                [q["points"] for q in graph[BASE]["lines"] if q["kind"] == "ridge"],
                BLUE,
            ),
            (
                "v42.1  ·  two joined spans",
                [q["points"] for q in graph[NEW]["lines"] if q["kind"] == "ridge"],
                BLUE,
            ),
            ("Human edit", labelled, GOLD),
        ]
    ):
        x = pad + (w + pad) * j
        panel = raw.copy()
        trace(panel, o, z, parts, col)
        pen.text((x, 39), label, fill=INK, font=font(16, True))
        sheet.paste(panel, (x, 64))
    sheet.save(OUT / "cambridge-bend.jpg", quality=94, optimize=True)
    w, h, pad = 295, 192, 12
    gallery = Image.new("RGB", (3 * (w + pad) + pad, 66 + 3 * (h + 52)), PAPER)
    pen = ImageDraw.Draw(gallery)
    pen.text((pad, 7), "Valleys on the same registered aerial", fill=INK, font=font(21, True))
    for j, label in enumerate(("v41", "v42.1", "Swiss survey")):
        pen.text((pad + j * (w + pad), 38), label, fill=INK, font=font(16, True))
    for i, (r, description) in enumerate(
        zip(
            (both, fresh, lost),
            ("Two recovered valleys retained", "Fresh sheet", "Remaining regression"),
            strict=True,
        )
    ):
        im, roof, g, ref = views[r["id"]]
        raw, o, z = crop(im, roof.buffer(1.1 / g).bounds, (w, h))
        draw = drawings[r["id"]]
        uid = r["id"].split("-")[0].removeprefix("ID_")
        before, after = r[BASE]["valley"], r[NEW]["valley"]
        y = 65 + (h + 52) * i
        pen.text((pad, y), f"{description} · {uid}", fill=INK, font=font(15, True))
        pen.text(
            (pad, y + 20),
            f"Matched {before['matched']} → {after['matched']}   |   False valleys {before['contradicted']} → {after['contradicted']}",
            fill=INK,
            font=font(13),
        )
        for j, parts in enumerate(
            [[q["points"] for q in draw[v]["lines"] if q["kind"] == "valley"] for v in (BASE, NEW)]
            + [ref["valley"]]
        ):
            panel = raw.copy()
            trace(panel, o, z, parts, GOLD if j == 2 else BLUE)
            gallery.paste(panel, (pad + j * (w + pad), y + 41))
    gallery.save(OUT / "survey-valleys.jpg", quality=93, optimize=True)


def write():
    stats = json.loads((OUT / "comparison.json").read_bytes())
    cam = json.loads((OUT / "cambridge.json").read_bytes())
    eight = json.loads((OUT / "eight-valleys.json").read_bytes())
    first = json.loads((trial.former.OUT / "comparison.json").read_bytes())
    drawings = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    scores = saved(OUT / "scores.json.gz")
    rendered(drawings, scores)
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "panel",
                "roof",
                "address",
                "drawing",
                "feature",
                "marked",
                "drawn",
                "matched",
                "missed",
                "confirmed_extra",
                "unconfirmed",
                "full",
                "covered_m",
                "marked_m",
            ]
        )
        for r in scores:
            for v in (BASE, NEW):
                for kind in ("ridge", "valley", "hip", "apex", "faces"):
                    d = r[v][kind]
                    w.writerow(
                        [
                            r["panel"],
                            r["id"],
                            NAMES.get(r["id"], ""),
                            v,
                            kind,
                            *[
                                d.get(key, "")
                                for key in (
                                    "marked",
                                    "drawn",
                                    "matched",
                                    "missed",
                                    "contradicted",
                                    "unconfirmed",
                                )
                            ],
                            len(d["whole"]) if "whole" in d else "",
                            d.get("coveredM", ""),
                            d.get("markedM", ""),
                        ]
                    )
    with (OUT / "remaining-new-false-valleys.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "panel",
                "roof",
                "v41_line_id",
                "start_x",
                "start_y",
                "end_x",
                "end_y",
                "native_metres_per_pixel",
            ]
        )
        for r in scores:
            ids = set(r["valleyAudit"].get("remainingAddedIds", []))
            for line in drawings[r["id"]][NEW]["lines"]:
                if line["id"] in ids:
                    w.writerow(
                        [
                            r["panel"],
                            r["id"],
                            line["id"],
                            *line["points"][0],
                            *line["points"][1],
                            drawings[r["id"]]["g"],
                        ]
                    )

    def delta(record, kind, metric, decimals=None):
        values = [record[v][kind].get(metric, 0) for v in (BASE, NEW)]
        return " → ".join(str(s) if decimals is None else f"{s:.{decimals}f}" for s in values)

    before, after = [cam["versions"][v]["material"] for v in (BASE, NEW)]
    body = [
        "# 29 Cambridge Road and the v41 false valleys",
        "",
        "v42.1 matches both marked spans at the bend and retains all eight surveyed valleys recovered by v41. On the 691-roof comparison, false valleys fell from 319 to 248. One other surveyed valley was lost. On the final independent sheet, false valleys fell from 50 to 38 and all six v41 matches survived. The trial is available in Scenes.",
        "",
        f"[Open v42.1 at Cambridge]({local_viewer(trial.former.CAMBRIDGE, 'bendguard')}) · [Open v41]({local_viewer(trial.former.CAMBRIDGE, 'crestrepair')})",
        "",
        "## Cambridge ridge bend",
        "",
        "![Original aerial, v41, v42.1 and the human edit](cambridge-bend.jpg)",
        "",
        "| Human span | v41 covered | v42.1 covered | v42.1 drawn | Full match |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for i in (3, 4):
        a, b = [
            next(s for s in cam["versions"][v]["spans"] if s["reference"] == i) for v in (BASE, NEW)
        ]
        body.append(
            f"| {b['lengthM']:.2f} m | {a['coveredM']:.2f} m | {b['coveredM']:.2f} m | {b['drawnM']:.2f} m | {'Yes' if b['full'] else 'No'} |"
        )
    body.extend(
        [
            "",
            f"The predicted joint is {cam['jointErrorM']:.2f} m from the edited joint on a {cam['gsd'] * 100:.1f} cm/pixel aerial. Across the six ridges longer than one metre, matches rose from {len(before['matches'])} to {len(after['matches'])}, full matches from {len(before['whole'])} to {len(after['whole'])}, and coverage from {before['coveredM']:.2f} to {after['coveredM']:.2f} of {after['markedM']:.2f} m. Twelve additional marks are 2.8–16.8 cm long and still unmatched. The three reference apexes and four of the six edited valleys match in both versions.",
            "",
            "## Valley comparison",
            "",
            "| Evaluation panel | Roofs | Matches | Misses | Confirmed false positives | Full lines | Marked length covered, m |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, label in PANELS:
        r = stats[k]
        body.append(
            f"| {label} | {r['roofs']} | "
            + " | ".join(
                delta(r, "valley", x) for x in ("matched", "missed", "contradicted", "full")
            )
            + " | "
            + delta(r, "valley", "coveredM", 1)
            + " |"
        )
    older = stats["original 691 surveys"]["valleyAudit"]
    lost = next(r for r in scores if r["valleyAudit"]["lostReferences"])
    body.extend(
        [
            "",
            "The 57 additional false valleys in v41 were a net count. Using one-to-one geometric matching of false lines, v41 introduced "
            f"{older['addedFalse']} and retired {older['retiredFalse']}. v42.1 removed {older['removedAdded']} of the newly introduced false lines and {older['removedOlder']} older false lines. {older['addedFalse'] - older['removedAdded']} of the new false lines remain. Their endpoints are in the linked audit.",
            "",
            f"The remaining lost match is survey roof {lost['id']}, reference {lost['valleyAudit']['lostReferences'][0]} on tile {lost['tile']}. All eight historical recoveries still match their original reference IDs, with {sum(q[NEW]['full'] for q in eight)} reaching the full-line threshold. On the fresh sheet, 62 of 68 marked valleys still have no match. Short overlaps can contribute covered metres even when an entire line fails the match test.",
            "",
            "![Two recovered valleys, a fresh roof and the lost survey match](survey-valleys.jpg)",
            "",
            "## Ridge comparison",
            "",
            "| Evaluation panel | Matches | Misses | Confirmed false positives | Full lines | Marked length covered, m |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, label in PANELS:
        r = stats[k]
        body.append(
            "| "
            + label
            + " | "
            + " | ".join(
                delta(r, "ridge", x) for x in ("matched", "missed", "contradicted", "full")
            )
            + " | "
            + delta(r, "ridge", "coveredM", 1)
            + " |"
        )
    body.extend(
        [
            "",
            "Cambridge was the only roof where the new bend detector changed a ridge. Neither new Swiss sheet demonstrated a further bend recovery. The 985 paired drawings had zero classified folds without two incident faces, zero detached apexes and zero overlapping face area. The photos support a piecewise surface at the Cambridge join. Accuracy of the pitch at that join remains unmeasured.",
            "",
            "## Training and release",
            "",
            "The fitting set comprised 700 separate surveyed roofs, with 290 more for calibration. Ridge training included eight surveyed bend examples, 407 controlled bends created on native roof photos, and their 407 straight controls. The valley surface scorer used 5,486 alternative lines on 87 of the fitting roofs, including 96 matches. The drainage check learned its junction geometry from 72 surveyed valley pairs on 56 fitting roofs. At inference, a single uncertain arm can draw support from a stronger arm at the same junction. Two weak arms cannot promote one another.",
            "",
            f"The first v42 test cut the 691-roof false count from 319 to {first['original 691 surveys'][trial.former.NEW]['valley']['contradicted']}, losing five other surveyed matches and one Mooroolbark match. For v42.1, 25 positives on the separate calibration roofs were tested at five small photo offsets. When the earlier and current models agree on a valley, v42.1 requires stronger evidence from both the photograph and the neighbouring faces before removing it. The trial uses the native aerial, footprint and machine predecessors. Survey heights and Mooroolbark edits were available only to the scorer on evaluation roofs.",
            "",
            "v42 drawings were frozen before scoring sheet 1168-12. After making the narrower change, v42.1 drawings were frozen again before scoring sheet 1168-11. The 96 roofs on each sheet were selected by footprint ID, with no physical overlap between fitting, calibration, historical or either new panel. Cambridge and the eight named valleys were monitored during development. The final fresh sheet tests generalisation.",
            "",
            "A line match requires the same fold type, orientation within 10°, lateral distance within 0.50 m and at least half of each segment covered. A full line requires at least 90% coverage in both directions. Local edits can be partial. Unmarked lines on those roofs are recorded separately from confirmed errors.",
            "",
            "[Per-roof comparison](per-roof.csv) · [Remaining new false valleys](remaining-new-false-valleys.csv) · [All eight historical branches](eight-valleys.json) · [Cambridge measurements](cambridge.json) · [Training and calibration](training.json) · [Fresh source imagery](source.json) · [Frozen predictions](first-drawing-seal.json) · [First trial results](../ridge-bends-valleys-v42/comparison.json)",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(body))


if __name__ == "__main__":
    write()
