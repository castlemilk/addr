"""Publish held-out, replay and human-edit comparisons for the aerial-only valley model."""

import csv
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point

from ..scene_training import atomic_json
from . import evaluate_aerial_valley_branches as run
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_junction_completion import COLORS, aggregate
from .report_roof_structure import font

OUT = run.OUT
OLD, NEW = run.BEFORE, run.AFTER
FRESH = "All three fresh survey areas"
SIMPLE = "Simple roofs in the three fresh areas"
REPLAY = "Previous 96 roofs and 23 marked valleys"
LOCAL = "Mooroolbark human edits"
PLAIN = ("One ridge only", "No marked folds")


def summarize(rows):
    return dict(
        roofs=len(rows),
        before=aggregate(rows, OLD),
        after=aggregate(rows, NEW),
        changed=sum(bool(r["actions"]) for r in rows),
        affectedActions=dict(Counter(q["action"] for r in rows for q in r["actions"])),
        recovered=sum(len(r["newlyMatched"]) for r in rows),
        lost=sum(len(r["lostMatches"]) for r in rows),
        missedWithCandidate=sum(len(r["missedWithProposal"]) for r in rows),
        missedWithoutCandidate=sum(len(r["missedWithoutProposal"]) for r in rows),
    )


def delta(r, k):
    return r[NEW]["valley"][k] - r[OLD]["valley"][k]


def replay_geometry(rows):
    """Explain the 23 marks only after independent scoring has completed."""
    by_id = {r["id"]: r for r in rows}
    counts = {
        key: Counter() for key in ("At least one end at the eave", "Both ends inside the roof")
    }
    reader = run.base.trial.reference.references
    with run.roster.area(run.REPLAY) as key:
        for tile in sorted({r["tile"] for r in rows}):
            for uid, _, roof, g, ref, _, _ in reader(key, tile):
                r = by_id[uid]
                for i, pts in enumerate(ref["valley"]):
                    eave = min(roof.boundary.distance(Point(p)) for p in pts) * g <= 0.5
                    out = counts[
                        "At least one end at the eave" if eave else "Both ends inside the roof"
                    ]
                    out["marked"] += 1
                    out["before"] += i in r[OLD]["valley"]["matches"]
                    out["after"] += i in r[NEW]["valley"]["matches"]
                    out["skipped"] += i in r["missedWithProposal"]
                    out["absent"] += i in r["missedWithoutProposal"]
    return counts


def choose_examples(fresh, replay, local, names):
    result = []

    def select(rows, predicate, title, negative=False):
        choices = sorted(
            [r for r in rows if predicate(r) and not any(r["id"] == q["id"] for q, _ in result)],
            key=lambda r: (delta(r, "coveredM"), r["id"]),
        )
        if choices:
            r = choices[0 if negative else len(choices) // 2]
            result.append((r, title or names.get(r["id"], r["id"])))
            return True
        return False

    def good(r):
        return bool(r["newlyMatched"]) and not r["lostMatches"]

    select(fresh, good, "New survey roof  ·  a marked valley recovered")
    select(
        fresh,
        lambda r: r["group"] in PLAIN and delta(r, "false") < 0,
        "New simple roof  ·  false valley removed",
    )
    if not select(replay, good, "Previous 23-valley test  ·  a marked valley recovered"):
        select(
            replay,
            lambda r: r[NEW]["valley"]["missed"] > 0,
            "Previous 23-valley test  ·  a valley still missed",
        )
    if len(result) < 3:
        select(
            fresh,
            lambda r: bool(r["lostMatches"]) or delta(r, "false") > 0,
            "New survey roof  ·  example of an error",
            True,
        )
    if not any(r["panel"] in run.roster.SHEETS for r, _ in result):
        select(
            fresh,
            lambda r: r[NEW]["valley"]["missed"] > 0,
            "New survey roof  ·  a remaining miss",
            True,
        )
    if not select(local, good, None) and not select(local, lambda r: r["actions"], None):
        select(local, lambda r: names.get(r["id"]) == "29 Cambridge Road", None)
    return result


def gallery(choices, drawings, version_label="v49", filename="comparison.jpg"):
    w, h, pad = 275, 208, 13
    stride = h + 100
    sheet = Image.new("RGB", (4 * w + 5 * pad, 74 + stride * len(choices) + 27), "#f7f5ee")
    pen = ImageDraw.Draw(sheet)
    ink = "#23352e"
    pen.text((pad, 7), "Valleys from a single aerial photograph", fill=ink, font=font(24, True))
    for j, (k, col) in enumerate(COLORS.items()):
        x = pad + 105 * j
        pen.line((x, 55, x + 20, 55), fill=ink, width=7)
        pen.line((x, 55, x + 20, 55), fill=col, width=3)
        pen.text((x + 26, 44), k.capitalize(), fill=ink, font=font(15))
    pen.ellipse((342, 47, 358, 63), outline="#aa7d1e", width=2)
    pen.text((366, 44), "Reference location for a gained or lost match", fill=ink, font=font(14))
    original = run.base.trial.reference.references
    for i, (r, label) in enumerate(choices):
        y = 74 + stride * i
        human = r["panel"] == "human"
        pen.text((pad, y), label, fill=ink, font=font(17, True))
        with run.roster.area(r["panel"]) as key:
            reader = run.base.trial.reference.references if human else original
            for uid, im, roof, g, ref, complete, _ in reader(key, r["tile"]):
                if uid != r["id"]:
                    continue
                if bool(complete) == human:
                    raise ValueError("Reference type differs from the sample")
                bounds = np.array(roof.bounds) + np.array([-1, -1, 1, 1]) * 1.18 / g
                source, origin, scale = crop(im, bounds, (w, h))
                for j, (version, title) in enumerate(
                    (
                        (None, "Original aerial"),
                        (OLD, "v48.1"),
                        (NEW, version_label),
                        ("ref", "Human edit" if human else "Survey"),
                    )
                ):
                    x = pad + (w + pad) * j
                    pen.text((x, y + 26), title, fill=ink, font=font(15, True))
                    panel = source.copy()
                    b = ImageDraw.Draw(panel)
                    for k, c in COLORS.items():
                        paths = (
                            ref[k]
                            if version == "ref"
                            else [
                                q["points"]
                                for q in drawings[uid][version]["lines"]
                                if q["kind"] == k
                            ]
                            if version
                            else []
                        )
                        for points in paths:
                            coords = [tuple(p) for p in (np.array(points) - origin) / scale]
                            b.line(coords, fill=ink, width=5 if k == "valley" else 3)
                            b.line(coords, fill=c, width=3 if k == "valley" else 1)
                    changes = r["newlyMatched"] + r["lostMatches"]
                    if changes:
                        cx, cy = (np.asarray(ref["valley"][changes[0]]).mean(0) - origin) / scale
                        b.ellipse((cx - 17, cy - 17, cx + 17, cy + 17), outline="#f8d46d", width=2)
                    sheet.paste(panel, (x, y + 50))
                break
            else:
                raise ValueError("No original photo for the scored roof")
        a, b = r[OLD]["valley"], r[NEW]["valley"]
        pen.text(
            (pad, y + h + 58),
            f"Misses {a['missed']} → {b['missed']}     False valleys {a['false']} → {b['false']}     Marked length covered {a['coveredM']:.2f} → {b['coveredM']:.2f} m",
            fill=ink,
            font=font(14),
        )
    pen.text(
        (pad, sheet.height - 25),
        "Swiss aerials and surveys © swisstopo  ·  Mooroolbark original imagery and saved human edits",
        fill=ink,
        font=font(13),
    )
    sheet.save(OUT / filename, quality=94, subsampling=0)


def table(k, s):
    a, b = s["before"]["valley"], s["after"]["valley"]
    return f"| {k} | {s['roofs']} | {b['marked']} | {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['full']} → {b['full']} | {a['coveredM']:.2f} → {b['coveredM']:.2f} | {b['markedM']:.2f} |"


HEADER = [
    "| Roofs | Count | Marked valleys | Missed | False positives | Full lines | Marked length covered (m) | Total marked length (m) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]


def main():
    rows = saved(OUT / "scores.json.gz")
    drawings = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if (
        len(rows) != seal["roofs"]
        or set(drawings) != {r["id"] for r in rows}
        or run.model.DIGEST(OUT / "drawings.json.gz") != seal["drawings"]
    ):
        raise ValueError("Unregistered drawing or score roster")
    fresh = [r for r in rows if r["panel"] in run.roster.SHEETS]
    replay = [r for r in rows if r["panel"] == run.REPLAY]
    local = [r for r in rows if r["panel"] == "human"]
    if (
        len(fresh) != seal["fresh"]
        or len(fresh) + len(replay) + len(local) != len(rows)
        or not all(r["complete"] for r in fresh + replay)
    ):
        raise ValueError("Incomplete held-out survey")
    known = json.loads((OUT.parent / "roof-plane-network-v38/examples.json").read_bytes())["local"]
    names = {r["id"]: r["address"] for r in known}
    groups = {
        FRESH: fresh,
        **{s.code: [r for r in fresh if r["panel"] == k] for k, s in run.roster.SHEETS.items()},
        SIMPLE: [r for r in fresh if r["group"] in PLAIN],
        REPLAY: replay,
        "Simple roofs in the previous test": [r for r in replay if r["group"] in PLAIN],
        LOCAL: local,
    }
    summaries = {k: summarize(v) for k, v in groups.items()}
    strata = {
        k: summarize([r for r in fresh if r["group"] == k])
        for k in sorted({r["group"] for r in fresh})
    }
    by_address = {names[r["id"]]: summarize([r]) for r in local}
    endpoints = replay_geometry(replay)
    choices = choose_examples(fresh, replay, local, names)
    gallery(choices, drawings)
    examples = [dict(id=r["id"], panel=r["panel"], title=label) for r, label in choices]
    atomic_json(
        OUT / "comparison.json",
        dict(
            groups=summaries,
            freshByShape=strata,
            local=by_address,
            examples=examples,
            replayEndpoints=endpoints,
        ),
    )
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Roof",
                "Region",
                "Address",
                "Survey shape",
                "Complete reference",
                "Version",
                "Marked",
                "Misses",
                "False positives",
                "Unconfirmed",
                "Full lines",
                "Marked metres covered",
                "Total marked metres",
                "Added",
                "Removed",
                "Reclassified",
            ]
        )
        for r in rows:
            actions = Counter(q["action"] for q in r["actions"])
            for v in (OLD, NEW):
                m = r[v]["valley"]
                writer.writerow(
                    [
                        r["id"],
                        r["panel"],
                        names.get(r["id"], ""),
                        r["group"],
                        r["complete"],
                        v,
                        m["marked"],
                        m["missed"],
                        m["false"],
                        m["unconfirmed"],
                        m["full"],
                        round(m["coveredM"], 3),
                        round(m["markedM"], 3),
                        actions["add"] if v == NEW else "",
                        actions["withhold"] if v == NEW else "",
                        actions["relabel"] if v == NEW else "",
                    ]
                )
    ep = json.loads((OUT / "endpoint-training.json").read_bytes())
    slopes = json.loads((OUT / "slope-training.json").read_bytes())
    develop = json.loads((OUT / "training.json").read_bytes())
    calibration = json.loads((OUT / "calibration.json").read_bytes())
    active = [k for k, threshold in calibration["policy"]["byFamily"].items() if threshold < 2]
    families = {
        "eave": "branches from an eave to a roof junction",
        "plane": "edges between inferred planes",
        "image": "image seams",
        "relabel": "reclassified crests",
    }
    fitted = set(ep["trainingIds"]) | set(slopes["trainingIds"]) | set(develop["trainingIds"])
    local_example = next(r["id"] for r, _ in choices if r["panel"] == "human")
    scene = next(r for r in known if r["id"] == local_example)
    link = scene["viewer"].replace("valleys=roofgeometry", "valleys=aerialbranches")
    lines = [
        "# Aerial valley accuracy against v48.1",
        "",
        "Both models received the original RGB aerial and the same roof outline. The final drawings were frozen before comparison with the survey and human edits. The previous 23-valley test is a replay. The third survey area (1166-11) was reserved after a preliminary drawing failed its geometry check in the first two areas. Its 96 roofs provide a separate confirmation.",
        "",
        f"[Open {scene['address']} in Scenes]({link}) · [See the drawings](comparison.jpg)",
        "",
        "## Valleys",
        "",
        "Read each pair from v48.1 to v49.",
        "",
        *HEADER,
    ]
    lines.extend(table(k, s) for k, s in summaries.items())
    lines.extend(["", "## Fresh survey by roof shape", "", *HEADER])
    lines.extend(table(k, s) for k, s in strata.items())
    lines.extend(["", "## Human edits by address", "", *HEADER])
    lines.extend(table(k, s) for k, s in by_address.items())
    lines += [
        "",
        "## Which marks moved",
        "",
        "| Roofs | Previously missed and now matched | Prior matches lost | Remaining misses with a proposed line | Remaining misses with no proposed line | Matched roof faces, before → after |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, s in summaries.items():
        lines.append(
            f"| {k} | {s['recovered']} | {s['lost']} | {s['missedWithCandidate']} | {s['missedWithoutCandidate']} | {s['before']['faces']['matched']} → {s['after']['faces']['matched']} |"
        )
    lines.extend(
        [
            "",
            "## Where the original 23 valleys end",
            "",
            "An endpoint counts as reaching the eave when it lies within half a metre of the roof outline.",
            "",
            "| Survey endpoints | Marks | Lines matched, before → after | Still missed with a matching proposal | Still missed without one |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, item in endpoints.items():
        lines.append(
            f"| {k} | {item['marked']} | {item['before']} → {item['after']} | {item['skipped']} | {item['absent']} |"
        )
    lines.extend(
        [
            "",
            "## Training and measurement",
            "",
            f"The endpoint detector fitted {len(ep['trainingIds']):,} roofs with {ep['trainingValleys']:,} marked valleys. Another {len(ep['epochIds'])} roofs selected the training epoch. Where the Christchurch annotations were partial, only labelled lines supplied negative examples. A second network learned the direction of slope on each roof face from {len(slopes['trainingIds']):,} surveyed roofs, with {len(slopes['epochIds'])} additional roofs on two separate tiles for epoch selection. At prediction time its only inputs are the photo and outline. The branch and simple-roof classifiers used {len(develop['trainingIds'])} roofs, including {develop['training']['simpleRoofs']} simple roofs. Training roofs can contribute to multiple stages. Another {len(develop['calibrationIds'])} buildings selected the drawing thresholds. The local human edits, previous 23-valley test and all three new survey areas were excluded from fitting and threshold selection.",
            "",
            "The model predicts line centres and endpoints, then checks competing paths against the image, eaves, crests and slope on both sides. It also groups pixels with similar estimated slopes into roof faces and tests the straight edges between them. The calibration compares separate acceptance thresholds for eave geometry, plane intersections, image seams and crest reclassification. Each roof can receive one new or reclassified valley. An additional weak valley can move to review. A new line must run between adjoining faces and stay inside the eaves between its endpoints.",
            "",
            f"Across these stages {len(fitted):,} distinct buildings fitted model weights. The selected policy automatically draws {', '.join(families[k] for k in active) or 'no additional lines'}. On the 290 calibration buildings the change recovered {int(calibration['delta'][0])} marked valleys and changed marked length covered by {calibration['delta'][2]:+.2f} m. The table above reports independent measurements.",
            "",
            "The survey covers full roofs. Simple roofs have at most one ridge, with no surveyed hips or valleys. The six local edits are partial, so their false positives count confirmed conflicts. Full lines require 90% mutual coverage, and length is the marked same-role line within 0.5 m of a drawing. A shorter or misplaced line can contribute metres without meeting the one-to-one line match.",
            "",
            "[Per-roof results](per-roof.csv) · [Model measurements](comparison.json) · [Drawing receipt](drawing-seal.json) · [Endpoint fit](endpoint-training.json) · [Slope fit](slope-training.json) · [Calibration](calibration.json) · [Southwestern survey](southwest/source.json) · [Northwestern survey](northwest/source.json) · [Third survey](confirmation/source.json)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    for k, s in summaries.items():
        print(table(k, s), flush=True)


if __name__ == "__main__":
    main()
