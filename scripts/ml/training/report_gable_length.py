"""Publish the crossing gable, remaining error groups and two successive independent surveys."""

import csv
import json
from collections import Counter

import numpy as np
from shapely.geometry import LineString

from ..scene_training import atomic_json
from . import evaluate_gable_length as trial
from . import report_simple_valleys as first_report
from .prepare_parallel_folds import saved

OUT = trial.OUT
SCENE = first_report.SCENE.replace("simplegables", "gablelength")


def failure(pred, refs):
    a = LineString(pred)
    v = pred[1] - pred[0]
    u = v / np.linalg.norm(v)
    nearest = []
    for i, goal in enumerate(refs):
        b = LineString(goal)
        delta = goal[1] - goal[0]
        angle = float(
            np.degrees(np.arccos(np.clip(abs(u @ delta) / max(0.000001, b.length), 0, 1)))
        )
        covered = b.intersection(a.buffer(0.50, cap_style="flat")).length
        share = a.intersection(b.buffer(0.50, cap_style="flat")).length / a.length
        pos = (goal - pred[0]) @ u
        axial = max(0, min(a.length, pos.max()) - max(0, pos.min()))
        gap = abs((goal.mean(0) - pred.mean(0)) @ (u[::-1] * [-1, 1]))
        paired = trial.first.old.former.line_match_pairs([goal.tolist()], [pred.tolist()])
        if paired:
            rank, why = 0, "Competes for an already matched span"
        elif angle <= 10 and covered > 0.15 and share > 0.03:
            rank, why = 1, "Aligned with only part of a marked valley"
        elif angle <= 10 and axial >= 0.6 and gap <= 1.5:
            rank, why = 2, "Parallel to a marked valley with a lateral offset"
        elif angle <= 35 and a.distance(b) <= 0.65 and axial >= 0.6:
            rank, why = 3, "Passes a marked valley at a different angle"
        else:
            rank, why = 4, "No nearby matching surveyed valley"
        nearest.append(
            (
                rank,
                -covered if rank < 2 else gap,
                angle,
                i,
                why,
                round(covered, 3),
                round(float(gap), 3),
            )
        )
    if not nearest:
        return "No valley marked on the roof", None, None, None, None
    _, _, angle, i, why, covered, offset = min(nearest)
    return why, i, round(angle, 1), covered, offset


def audit(drawings):
    ledger = json.loads((OUT / "29-valley-audit.json").read_bytes())
    remaining = {}
    for r in ledger:
        if r[trial.NEW] is not None:
            remaining.setdefault(r["roof"], []).append(r)
    tiles = {(r["panel"], r["tile"]) for r in drawings if r["id"] in remaining}
    data = {r["id"]: r for r in drawings}
    records = []
    for a, t in sorted(tiles):
        with trial.roster.area(a) as key:
            for uid, _, _, g, ref, _, _ in trial.first.old.first.references(key, t):
                if uid not in remaining:
                    continue
                q = data[uid]
                lines = {s["id"]: s for s in q[trial.NEW]["lines"] if s["kind"] == "valley"}
                refs = np.array(ref["valley"]).reshape(-1, 2, 2) * g
                for prev in remaining[uid]:
                    name = prev[trial.NEW]
                    p = np.array(lines[name]["points"]) * g
                    why, i, angle, covered, offset = failure(p, refs)
                    records.append(
                        dict(
                            roof=uid,
                            earlierLine=prev["priorLine"],
                            currentLine=name,
                            reason=why,
                            nearestReference=i,
                            angleDifferenceDeg=angle,
                            nearbyReferenceLengthM=covered,
                            axisOffsetM=offset,
                        )
                    )
    if len(records) != len([r for r in ledger if r[trial.NEW] is not None]):
        raise ValueError("Incomplete remaining-branch diagnosis")
    with (OUT / "remaining-false-valleys.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]) if records else ["roof", "reason"])
        writer.writeheader()
        writer.writerows(records)
    return Counter(r["reason"] for r in records)


def report():
    trial.verify()
    drawings = saved(OUT / "drawings.json.gz")
    by_id = {r["id"]: r for r in drawings}
    first_target = next(
        r for r in saved(trial.first.OUT / "drawings.json.gz") if r["id"] == trial.first.TARGET
    )
    row = by_id[trial.first.TARGET]
    ridge = first_report.picture(
        row, folder=OUT, ensemble=trial.NEW, label="v43.1 with laser heights"
    )
    groups = audit(drawings)
    results = json.loads((OUT / "comparison.json").read_bytes())
    labels = (
        "Mooroolbark human edits",
        "Original 691 surveys",
        "Earlier 288 surveys",
        "First 96 survey roofs",
        "Fresh survey roofs",
    )
    head = "| Panel | Roofs | Valley length covered, m | Misses | Confirmed false valleys | Full lines |\n|---|---:|---:|---:|---:|---:|"
    tables = {
        v: head + "\n" + "\n".join(first_report.format_row(n, results[n], v) for n in labels)
        for v in (trial.NATIVE, trial.NEW)
    }
    score = saved(OUT / "scores.json.gz")
    geometry = [r[trial.NEW]["structure"] for r in score]
    first_stats = json.loads((trial.first.OUT / "comparison.json").read_bytes())
    earlier = json.loads((trial.first.old.OUT / "comparison.json").read_bytes())[
        "original 691 surveys"
    ][trial.first.old.BASE]["valley"]
    v43 = first_stats["Original 691 surveys"][trial.first.NEW]["valley"]
    new = results["Original 691 surveys"][trial.NEW]["valley"]
    eight = json.loads((OUT / "eight-valleys.json").read_bytes())
    detail = json.loads((OUT / "28141ef5.json").read_bytes())
    target = detail[trial.NEW][3]
    old = detail[trial.OLD][3]
    wing = next(q for q in first_target["wing"] if "ridge" in q)
    if row[trial.NEW]["lines"] != first_target[trial.first.NEW]["lines"]:
        raise ValueError("Check the case geometry before reusing its ridge report")
    cambridge = json.loads((trial.first.OUT / "cambridge.json").read_bytes())
    oldridge = cambridge[trial.OLD]["material"]
    newridge = cambridge[trial.first.NEW]["material"]
    splits = json.loads((OUT / "training.json").read_bytes())
    reason_list = "\n".join(f"- {why} ({n})" for why, n in groups.most_common())
    atomic_json(
        OUT / "scoring-receipt.json",
        dict(
            frozenPredictions=trial.model.DIGEST(OUT / "drawings.json.gz"),
            scores=trial.model.DIGEST(OUT / "scores.json.gz"),
            checkpoint=trial.model.DIGEST(trial.model.CARD),
            remainingGroups=dict(groups),
            ridgeAt28141EF5=ridge,
            structuralIssues={
                k: sum(b[k] for b in geometry)
                for k in ("withoutTwoFaces", "detachedApexes", "overlapM2")
            },
        ),
    )
    summary = f"""# A smaller gable meeting a larger roof

The straight ridge of the smaller gable and its two drainage valleys meet at one point on 28141EF5. v43.1 recovers the outer valley lost in v42.1 and retains all eight previously recovered survey branches. Across the original 691 roofs, the model now gains covered metres as well as removing false valleys.

![Original aerial, v42.1, v43.1 and surveyed roof creases](28141ef5.jpg)

## 28141EF5

The northern outer branch measures {target["lengthM"]:.2f} m. Coverage increased from {old["coveredM"]:.2f} m to {target["coveredM"]:.2f} m. The aerial plus footprint supplies the smaller gable’s side-eave direction. Independent heights locate the point where one side stops rising away from the valley. Both the aerial-only and height-assisted predictions pass the 90% full-line test on this branch.

The added ridge draws {wing["measuredSpanM"]:.2f} m and covers the entire {ridge["markedM"]:.2f} m surveyed crest. Its far endpoint extends {ridge["unsupportedM"]:.2f} m beyond the reference. The two southern valley spans still miss the line-matching tolerance. Whole-roof marked valley length increased from {results["28141EF5"][trial.OLD]["valley"]["coveredM"]:.2f} to {results["28141EF5"][trial.NEW]["valley"]["coveredM"]:.2f} of {results["28141EF5"][trial.NEW]["valley"]["markedM"]:.2f} m. [Four individual valley spans](28141ef5.json) · [Ridge and face checks](scoring-receipt.json)

## Valley measurements against v42.1

Each pair uses the same aerial and footprint. The Swiss height-assisted run also uses the public 0.5 m laser surface. The six local edits have aerial evidence only. The first 96-roof sheet was held out for v43 and is a replay for v43.1. A different set of 96 roofs was frozen for the final test. [Fresh source imagery](source.json) · [Independent height data](height-sources.json)

{tables[trial.NEW]}

On the original 691 roofs, v43 removed more false lines ({v43["contradicted"]}) and lost marked length ({v43["coveredM"]:.1f} m). v43.1 covers {new["coveredM"]:.1f} m with {new["contradicted"]} false valleys. The earlier v41 covered {earlier["coveredM"]:.1f} m and drew {earlier["contradicted"]} false valleys. [First trial and aerial comparison](../simple-roof-valleys-v43/README.md)

## Aerial-only comparison

{tables[trial.NATIVE]}

## The eight recovered valleys and the 29 false lines

{sum(r[trial.NEW]["matched"] for r in eight)} of the eight recovered valleys match, with {sum(r[trial.NEW]["full"] for r in eight)} full-length matches. Of the 29 specifically flagged false lines, {29 - sum(groups.values())} cleared and {sum(groups.values())} remain. The check includes geometrically equivalent replacement traces. [All eight marks](eight-valleys.json) · [All 29 outcomes](29-valley-audit.json)

{reason_list}

The groups describe disagreement with the surveyed geometry. The per-line file includes the nearest reference, heading and overlapping length wherever a reference exists. [Remaining false lines](remaining-false-valleys.csv)

## Straight ridges at Cambridge

At 29 Cambridge Road the model uses v41’s straight crest. The local edit marks two spans at a bend. Agreement against the six edited ridges longer than one metre changes from {len(oldridge["matches"])}/6 to {len(newridge["matches"])}/6, and from {oldridge["coveredM"]:.2f} m to {newridge["coveredM"]:.2f} m of {newridge["markedM"]:.2f} m. [Open the opt-in drawing in Scenes]({SCENE})

## What changed in the model

v43 fits straight roof-plane intersections. Joined valley arms can identify a projecting gable, and the ridge needs a measured fall on both sides. Moving a junction or splitting its face requires the resulting creases to remain on both adjacent faces. A simple four-plane replacement of the entire building failed the separate development check and was excluded from inference.

v43.1 also learns how many metres of an uncertain line coincide with a surveyed valley. The fitting set had {len(splits["trainingIds"])} roofs, and a disjoint set of {len(splits["validationIds"])} calibrated the decision thresholds. A substantial, partially correct run can contribute evidence even if the drawing fails the whole-line match. On the separate calibration examples flagged by v43, the length check preserved {splits["calibration"]["measured"]["preservedM"]:.2f} of {splits["calibration"]["measured"]["supportedM"]:.2f} measured metres. The inherited height detector had 1,133 fitting roofs, including 433 outside the current 700. All its training buildings were also excluded from the test. [Training and calibration](training.json)

The final comparison includes {len(drawings):,} buildings. It found {sum(r["withoutTwoFaces"] for r in geometry)} detached fold lines, {sum(r["detachedApexes"] for r in geometry)} detached apexes and {sum(r["overlapM2"] for r in geometry):.4f} m² of overlapping faces. The 96 new footprints on sheet {trial.roster.SHEET} were reserved by building identity. Both versions were drawn and sealed before the new reference folds were opened. A match requires the right fold type, a heading within 10°, lateral separation within 0.5 m and at least half of both lines covered. A full match requires 90% coverage in both directions. Unmarked proposals on partially edited Mooroolbark roofs are tracked separately. [Per-roof results](per-roof.csv) · [Frozen predictions](first-drawing-seal.json)

The height grid is derived from airborne LiDAR. The separate reference building geometries come from stereo aerial surveys. [swisstopo surface raster](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster) · [swisstopo building geometry](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta)
"""
    (OUT / "README.md").write_text(summary)


if __name__ == "__main__":
    report()
