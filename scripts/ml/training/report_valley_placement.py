"""Publish paired valley scores and original aerial comparisons for the two field trials."""

from pathlib import Path

import matplotlib
import numpy as np
from shapely.geometry import Polygon

from . import check_valley_outlets as run
from .prepare_parallel_folds import saved

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patheffects import Normal, Stroke

OUT = run.first.OUT
BEFORE, AFTER = "v27.1", "v28.1"
GROUPS = {
    "replay290": "Earlier 290 Christchurch roofs",
    "first45": "First 45 new roofs, revisited for endpoint changes",
    "unseen60": "Final 60 unseen roofs",
    "all395": "All 395 Christchurch roofs",
}
COLORS = ("#f3ab54", "#4be0c1", "#fff1a3")


def local_candidate_audit():
    draws = saved(run.LOCAL)
    report = []
    for rec, scene, obj, marks, _complete, photo in run.first.human.human_cases(Path("data")):
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        _, g = run.first.scenes.grid(scene)
        frame = run.model.evidence.Frame(photo, roof, g, None, photo)
        transform = np.asarray(scene["pixel_to_meters"])
        candidates = run.model.evidence.photo_candidates(frame)
        guesses = [(np.c_[p / g, [1, 1]] @ transform).tolist() for p in candidates]
        marks = [p for k, p in marks if k == "valley"]
        rows = draws[obj["id"]]["automatic"]["lines"]
        auto = run.first.human.valleys(rows, transform)
        matched = {i for i, _ in run.first.human.line_match_pairs(marks, auto)}
        missed = [i for i in range(len(marks)) if i not in matched]
        pairs = run.first.human.line_match_pairs([marks[i] for i in missed], guesses)
        available = {missed[i]: j for i, j in pairs}
        report.append(
            dict(
                scene=scene["id"],
                id=obj["id"],
                source=scene["image_sha256"],
                human=rec["reviewSha256"],
                candidates=len(candidates),
                missed=len(missed),
                visibleCandidates=[
                    dict(mark=i, candidatePixels=(candidates[j] / g).round(3).tolist())
                    for i, j in available.items()
                ],
                noCandidate=[i for i in missed if i not in available],
            )
        )
    run.atomic_json(
        OUT / "mooroolbark-candidate-audit.json",
        dict(rows=report, drawingSeal=run.digest(run.SEAL)),
    )
    return sum(r["missed"] for r in report), sum(len(r["visibleCandidates"]) for r in report)


def draw_line(axis, points, colour, *, dotted=False):
    x, y = np.asarray(points).T
    axis.plot(
        x,
        y,
        color=colour,
        linewidth=2.3,
        solid_capstyle="round",
        linestyle=(0, (1.3, 1.6)) if dotted else "-",
        path_effects=[Stroke(linewidth=3.5, foreground="#172521"), Normal()],
    )
    axis.scatter(x, y, s=11, c=colour, linewidths=0.45, edgecolors="#173330", zorder=4)


def photo_sheet(rows):
    fresh = [r for r in rows if r["group"] == "unseen60"]

    def rank(r):
        before, after = r["automatic"][BEFORE], r["automatic"][AFTER]
        return (
            after["matched"] - before["matched"],
            before["false"] - after["false"],
            after["valleyM"] - before["valleyM"],
        )

    chosen = ["1938591", "2104438", max(fresh, key=rank)["id"]]
    fig, axes = plt.subplots(3, 4, figsize=(12.3, 9.6))
    fig.patch.set_facecolor("#f8f8f3")
    fig.subplots_adjust(top=0.875, bottom=0.065, left=0.03, right=0.98, hspace=0.36, wspace=0.035)
    fig.text(
        0.034, 0.959, "Where the valleys land", fontsize=22, fontweight="bold", color="#153c34"
    )
    fig.text(
        0.035,
        0.925,
        "Christchurch  ·  Original 7.5 cm aerial photographs  ·  Automatic drawings",
        fontsize=11,
        color="#476158",
    )
    titles = (
        "Original aerial",
        "Earlier model · v27.1",
        "Revised model · v28.1",
        "Later-flight reference",
    )
    for col, ax in enumerate(axes[0]):
        ax.set_title(titles[col], fontsize=11, pad=16, color="#213e34", fontweight="bold")
    by_id = {r["id"]: r for r in rows}
    for i, uid in enumerate(chosen):
        ds = run.panel if uid in run.panel.roster()[1] else run.first.dataset(uid)
        photo, roof, g, _, native = ds.inputs(uid)
        _, _, refs, _, _ = run.truth(uid)
        stages = run.layers(uid)
        row = by_id[uid]["automatic"]
        ring = np.asarray(roof.exterior.coords)
        centre = (ring.min(0) + ring.max(0)) / 2
        half = max(np.ptp(ring, axis=0).max() / 2 + 0.88 / g, 4.0 / g)
        for j, ax in enumerate(axes[i]):
            ax.imshow(
                native,
                extent=(-0.5, photo.width - 0.5, photo.height - 0.5, -0.5),
                interpolation="antialiased",
            )
            ax.set_box_aspect(0.82)
            ax.set_aspect("auto")
            # The plotted pixels retain the native aspect ratio in this rectangular viewport.
            ax.set_xlim(centre[0] - half / 0.82, centre[0] + half / 0.82)
            ax.set_ylim(centre[1] + half, centre[1] - half)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j in (1, 2):
                version = (BEFORE, AFTER)[j - 1]
                for line in stages[version]["automatic"]["lines"]:
                    if line["kind"] == "valley":
                        draw_line(ax, line["points"], COLORS[j - 1])
                k = row[version]
                caption = f"{k['matched']}/{k['referenceValleys']} matched   ·   {k['valleyM']:.1f} m covered"
            elif j == 3:
                for ref in refs["valley"]:
                    draw_line(ax, ref, COLORS[2], dotted=True)
                caption = f"{len(refs['valley'])} verified " + (
                    "valley" if len(refs["valley"]) == 1 else "valleys"
                )
            else:
                caption = ("Confirmation roof " if i == 2 else "Roof ") + uid
            ax.text(
                0,
                -0.055,
                caption,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9.0,
                color="#203a33",
                fontweight="bold" if j == 0 else "normal",
            )
    fig.text(
        0.035,
        0.025,
        "Dots mark line ends. Covered metres include partial matches.   |   Imagery © Toitū Te Whenua Land Information New Zealand, CC BY 4.0.",
        fontsize=8.6,
        color="#53685e",
    )
    fig.savefig(
        OUT / "valley-comparison.jpg",
        dpi=140,
        facecolor=fig.get_facecolor(),
        pil_kwargs={"quality": 93},
    )
    plt.close(fig)
    return chosen


def comparison(a, b, key, digits=0):
    return f"{a[key]:.{digits}f} → {b[key]:.{digits}f}"


def table(sets, tier):
    lines = [
        "| Christchurch roofs | Verified valleys | Matches | Misses | Confirmed false valleys | Length covered | Unresolved drawings |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, name in GROUPS.items():
        v = sets[group][tier]
        a, b = v[BEFORE], v[AFTER]
        lines.append(
            f"| {name} | {a['referenceValleys']} | {comparison(a, b, 'matched')} | {comparison(a, b, 'missed')} | {comparison(a, b, 'false')} | {comparison(a, b, 'valleyM', 1)} m of {sets[group]['referenceM']:.1f} m | {comparison(a, b, 'unresolved')} |"
        )
    return "\n".join(lines)


def placement(sets):
    lines = [
        "| Automatic drawing | Valleys matched by both | Mean sideways error | Mean error at both tips | Eave tips | Mean error at eave tips |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, name in GROUPS.items():
        p = sets[group]["automatic"]["paired"]
        vals = []
        for k in ("lateral", "markedTip", "eaveTip"):
            if not p[BEFORE][k]:
                vals.append("—")
            else:
                vals.append(" → ".join(f"{100 * p[v][k]['mean']:.1f} cm" for v in (BEFORE, AFTER)))
        lines.append(f"| {name} | {p['n']} | {vals[0]} | {vals[1]} | {p['eaveEnds']} | {vals[2]} |")
    return "\n".join(lines)


def run_report():
    summary = run.first.old.read(run.RESULTS)
    sets = summary["sets"]
    rows = saved(run.ROWS)
    if summary["ledger"] != run.digest(run.ROWS) or len(rows) != 395:
        raise ValueError("Valley report ledger differs from the sealed score")
    chosen = photo_sheet(rows)
    by_id = {r["id"]: r for r in rows}
    descriptions = []
    for uid in (*chosen, "2107512", "2120705", "2070775"):
        r = by_id[uid]["automatic"]
        a, b = r[BEFORE], r[AFTER]
        descriptions.append(
            f"| {uid} | {a['referenceValleys']} | {comparison(a, b, 'matched')} | {comparison(a, b, 'false')} | {comparison(a, b, 'valleyM', 1)} m |"
        )
    local = summary["local"]["sets"]
    image_misses, visible_misses = local_candidate_audit()
    local_rows = []
    for t in run.TIERS:
        a, b = local[t][BEFORE], local[t][AFTER]
        local_rows.append(
            f"| {t.capitalize()} | {a['marked']} | {comparison(a, b, 'matched')} | {comparison(a, b, 'missed')} | {comparison(a, b, 'confirmedFalsePositives')} | {comparison(a, b, 'matchedM', 1)} m of {a['markedM']:.1f} m | {comparison(a, b, 'unresolved')} |"
        )
    trial = sets["first45"]["automatic"]
    fresh = sets["unseen60"]["automatic"]
    final = sets["all395"]["automatic"]
    note = (
        f"The earlier model missed {trial[BEFORE]['missed']} valleys on the first 45 new roofs. "
        f"The first placement pass (v28) missed {trial['v28']['missed']} and the outlet check (v28.1) missed {trial[AFTER]['missed']}. "
        f"The final 60 roofs were reserved before the outlet check was implemented. On those roofs, {fresh['gained']} newly matched valleys and {fresh['lost']} lost match account for the net change. "
        f"Across all 395 roofs the counts were {final['gained']} gained and {final['lost']} lost."
    )
    fresh_changes = [
        r
        for r in rows
        if r["group"] == "unseen60"
        and (
            r["automatic"]["lost"]
            or r["automatic"][AFTER]["false"] > r["automatic"][BEFORE]["false"]
        )
    ]
    exceptions = ", ".join(r["id"] for r in fresh_changes) or "None"
    w = run.first.old.read(run.model.parent.WEIGHTS)["physical"]
    report = f"""# Valley placement on original aerials

The earlier model is v27.1. The revised detector first finds a drainage line where two measured roof faces slope together, then checks the direction and outlet against the original photograph. It uses the 2020–21 laser flight at inference in Christchurch. A separate 2024–25 flight supplies the evaluation. The Mooroolbark check uses signed human edits and the original aerials.

## Automatic tracing

{table(sets, "automatic")}

{note}

## Placement and endpoints

{placement(sets)}

Errors are measured on the same reference valleys matched by both versions. Sideways error is the average distance to the drawn centreline along the shared length. Tip error is the distance between corresponding marked and drawn endpoints. An eave tip lies within 0.75 m of the footprint boundary on the reference drawing. The full [machine-readable results](confirmation/results.json) also give medians and the subset of lines that moved.

On 2104438, the original line ended at a concave eave. The earlier laser suggested moving the outlet about 0.9 m along the eave, where the native photograph had weaker support. v28.1 checks the visible outlet before moving an existing line and checks the last part of an extension independently. The original line coordinates remain available in the edit history.

![Three roofs photographed and traced before and after the change](valley-comparison.jpg)

| Example roof | Reference valleys | Matches | Confirmed false valleys | Length covered |
|---|---:|---:|---:|---:|
{chr(10).join(descriptions)}

On 2107512 the two remaining false valleys away from the gable step disappeared, and 28.77 m of measured ridge stayed covered. The long metal roof at 2070775 has several marked channel sections. Its partial length can count even when the prediction falls short of a whole-branch match.

**Needs review.** On 2120705 the later flight supports the valley type in both drawings, but the new endpoint turns the line 12.4° away from the reference direction. The earlier drawing was 5.2° away. The new line fails the 10° match tolerance. New-area roofs with a lost match or a higher confirmed false count are **{exceptions}**.

## Expanded review drawing

{table(sets, "review")}

The review drawing has its own competing folds and junction checks. Its geometry is scored independently of the automatic drawing.

## Mooroolbark human edits

| Drawing | Human-marked valleys | Matches | Misses | Confirmed false valleys | Length covered | Unresolved drawings |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(local_rows)}

One of the six roofs has a complete human check. Five have partial edits, so additional predictions there can remain unresolved. These scenes supply original photos without a registered roof-height survey. The image-only classifier did not reach its calibration threshold. The image-only path can still extend an existing valley where a photographed seam reaches an inward corner.

Of the {image_misses} missed human marks, {visible_misses} already have a matching line in the image detector's full set of candidates. These are targets for better classification and selection. The other {image_misses - visible_misses} need a different candidate or better endpoints to meet the same match tolerance. The audit uses human marks to diagnose misses after scoring. [Mooroolbark candidate audit](mooroolbark-candidate-audit.json).

At 7 Greenville Street, all three missed human-marked valleys have usable image candidates. At 29 Cambridge Road, only one of the five misses does. At 255A Manchester Road, both versions locate the north-west and middle-east returns among six previously traced seams. The middle-west return still needs a check. Those six seam locations have assisted labels without signed fold types. [Open the Manchester drawing](http://127.0.0.1:3008/scenes?scene=mooroolbark-50011498-17-118443-80406&object=197c06aee5740fb9&layer=model&valleys=placement).

## Training and scoring

The trough classifier was fitted on 91 roofs. It saw {w["trainPos"]} positive and {w["trainNeg"]} negative examples. Its threshold was selected on 37 geographically separate calibration roofs, where it accepted {w["calibrationTP"]} of {w["calibrationPos"]} labelled valley candidates with {w["calibrationFP"]} false accepts. Final-geometry results above include candidate generation, competing folds and endpoint placement. Checked human lines and pre-existing junctions are protected during inference.

Christchurch reference lines come from visible aerial seams independently supported by continuous inward-facing slopes on the later flight. They cover a subset of all visible roof structure. A counted line match requires a direction within 10°, a horizontal tolerance of 0.5 m and overlap with at least half of each line, using one-to-one matching. Covered metres also count partial overlap, and count each portion of a reference once. A confirmed false valley contradicts the verification evidence. A drawing with insufficient evidence remains unresolved.

The 290-roof replay checks historical cases, the next 45 roofs were used to diagnose a first-pass regression, and the last 60 roofs form the independent confirmation sample. Each new panel contains equal numbers of rectangular, offset and re-entrant footprints, and was registered before its later-flight results were available. All three model versions use identical photographs and the same references within each panel.

Use **Valley placement (v28.1)** in the scene reviewer's roof comparison. For survey-backed inference on a registered Christchurch building, run `task property:roof-network:trace-height-ridges CLI_ARGS="1938591 --version v28.1"`. To reproduce the complete training and two survey checks, run `task property:roof-network:evaluate-valley-placement`. [Per-roof scores](confirmation/per-roof.csv) · [Local scores and signed-image checks](mooroolbark.json) · [First-pass evaluation](results.json).

Imagery and elevation data © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. [2025 aerial imagery](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [2020–21 survey](https://data.linz.govt.nz/layer/d3W4HggwsqdVL7R/canterbury-christchurch-lidar-point-cloud-2020-2021/) · [2024–25 survey](https://data.linz.govt.nz/layer/d3Wpd6gJGx22xgb/canterbury-christchurch-lidar-point-cloud-2024-2025/).
"""
    (OUT / "README.md").write_text(report)


if __name__ == "__main__":
    run_report()
