"""Publish the frozen Christchurch comparison with paired aerials and one row per site."""

import csv

import matplotlib
import numpy as np

from . import evaluate_gable_valley_roofs as evaluation
from . import report_gable_abutments as sources

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke

panel = evaluation.panel
BASE = "v23.1"
NEW = "v24.1"
GABLE = "2107512"
VALLEYS = "1938591"
INK = "#20362e"
STYLE = {
    "crest": ("#75e4ce", "-", 1.8),
    "join": ("white", (0, (1, 2)), 2.6),
    "trough": ("#66e9ff", (0, (1, 2)), 2.8),
    "valley": ("#ffcf66", "-", 2.1),
    "false": ("#ff826b", "-", 2.6),
}


def stroke(ax, p, kind):
    color, style, width = STYLE[kind]
    ax.plot(
        *np.asarray(p).T,
        color=color,
        lw=width,
        ls=style,
        solid_capstyle="round",
        dash_capstyle="round",
        path_effects=[Stroke(linewidth=width + 1.3, foreground="#233630"), Normal()],
    )


def valley_detail(row):
    drawings, references = evaluation.datasets()
    g = references[VALLEYS]["g"]
    reference_valleys = references[VALLEYS]["refs"]["valley"]
    valid = [i for i, decision in enumerate(row["valleyReferenceChecks"]) if decision["accepted"]]
    truth = [reference_valleys[i] for i in valid]
    lines = [
        line["points"]
        for line in drawings[VALLEYS]["automatic"][NEW]["lines"]
        if line["kind"] == "valley"
    ]
    pairs = evaluation.old.bench.scoring.line_match_pairs(
        (np.asarray(truth) * g).tolist(), (np.asarray(lines) * g).tolist()
    )
    scores = row["automatic"]
    extra = set(scores[NEW]["matchedValleyIds"]) - set(scores[BASE]["matchedValleyIds"])
    observed = [(truth[i], lines[j]) for i, j in pairs if valid[i] in extra]
    if len(observed) != 2:
        raise ValueError("The illustrated two-valley gain changed")
    targets, guesses = zip(*observed, strict=True)

    def gap(lines):
        a, b = np.asarray(lines) * g
        return float(np.linalg.norm(a[:, None] - b, axis=2).min())

    return targets, gap(targets), gap(guesses)


def figure(rows, detail):
    drawings, references = evaluation.datasets()
    fig = plt.figure(figsize=(10.5, 7.3), facecolor="#f6f6f1")
    fig.text(
        0.035, 0.944, "A gable step and two genuine valleys", fontsize=20, weight="bold", color=INK
    )
    for i, title in enumerate(
        ("Survey reference", f"Earlier model · {BASE}", f"Newer weights · {NEW}")
    ):
        fig.text(0.035 + i * 0.315, 0.878, title, color=INK, fontsize=11.5, weight="bold")

    for row, uid in enumerate((GABLE, VALLEYS)):
        r, ref = rows[uid], references[uid]
        im, _, g, _, photo = panel.inputs(uid)
        scores = r["automatic"]
        joins = [join for join in ref["physicalJoins"] if join["verified"]]
        if uid == GABLE:
            (join,) = joins
            focus = np.asarray(join["edge"])
            caption = f"{uid}  ·  The two offset ridges meet at a step. Both models draw two valleys along it."
        else:
            targets, _, drawn_gap = detail
            focus = np.asarray(targets).reshape(-1, 2)
            caption = f"{uid}  ·  The newer weights find both valleys. Their endpoints remain {drawn_gap:.2f} m apart."
        center = (focus.min(0) + focus.max(0)) / 2
        half_height = max(0.5 * np.ptp(focus[:, 1]) + 1.25 / g, 2.8 / g)
        half_width = max(half_height * 1.65, 0.5 * np.ptp(focus[:, 0]) + 1.25 / g)
        half_height = half_width / 1.65
        left, right = center[0] - half_width, center[0] + half_width
        top, bottom = center[1] - half_height, center[1] + half_height
        y = 0.565 - row * 0.361
        for col, version in enumerate((None, BASE, NEW)):
            ax = fig.add_axes([0.035 + col * 0.315, y, 0.300, 0.270])
            ax.imshow(
                photo, extent=(-0.5, im.width - 0.5, im.height - 0.5, -0.5), interpolation="nearest"
            )
            ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
            ax.axis("off")
            if version is None:
                if uid == GABLE:
                    for crest in join["ridges"]:
                        stroke(ax, crest, "crest")
                    stroke(ax, join["edge"], "join")
                else:
                    for p in targets:
                        stroke(ax, p, "trough")
                bx, by = left + 0.05 * (right - left), bottom - 0.07 * (bottom - top)
                ax.plot(
                    [bx, bx + 2 / g],
                    [by, by],
                    lw=2.1,
                    color="white",
                    path_effects=[Stroke(linewidth=3.4, foreground=INK), Normal()],
                )
                ax.annotate(
                    "2 m",
                    (bx, by),
                    xytext=(0, 4),
                    textcoords="offset points",
                    fontsize=8,
                    color="white",
                    path_effects=[Stroke(linewidth=2, foreground=INK), Normal()],
                )
            else:
                false = {h["id"] for h in scores[version]["atJoin"] if h["confirmedFalse"]}
                if uid == GABLE and len(false) != 2:
                    raise ValueError("The illustrated gable failure changed")
                for line in drawings[uid]["automatic"][version]["lines"]:
                    if line["id"] in false:
                        stroke(ax, line["points"], "false")
                    elif uid == GABLE and line["kind"] == "ridge":
                        stroke(ax, line["points"], "crest")
                    elif uid == VALLEYS and line["kind"] == "valley":
                        stroke(ax, line["points"], "valley")
        fig.text(0.035, y - 0.033, caption, color=INK, fontsize=10)
    handles = [
        Line2D([], [], color=color, ls=style, lw=2.3)
        for color, style in (
            ("#26796e", "-"),
            ("#43554d", ":"),
            ("#158197", ":"),
            ("#a76a12", "-"),
            ("#c74932", "-"),
        )
    ]
    fig.legend(
        handles,
        ["Ridge", "Gable step", "Verified valley", "Model valley", "False valley at step"],
        ncol=5,
        loc="lower left",
        bbox_to_anchor=(0.025, 0.075),
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.035,
        0.042,
        "Matched crops from the 2025 Christchurch aerial  ·  Imagery © Toitū Te Whenua LINZ, CC BY 4.0",
        fontsize=8,
        color="#4f6158",
    )
    fig.savefig(panel.OUT / "comparison.jpg", dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


def export_rows(rows):
    shared = (
        "building_id",
        "tile",
        "later_building_returns",
        "verified_gable_joins",
        "verified_valleys",
        "reference_ridge_m",
    )
    fields = (
        "confirmed_false_valleys",
        "false_at_gable",
        "missed_valleys",
        "unresolved_valleys",
        "ridge_covered_m",
        "ridge_drawn_m",
    )
    with (panel.OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*shared, *(f"{v}_{k}" for v in (BASE, NEW) for k in fields)])
        for uid, r in sorted(rows.items()):
            a = r["automatic"]
            values = [
                uid,
                r["area"],
                r["laterPoints"],
                r["confirmedJoins"],
                r["referenceValleys"],
                round(a[BASE]["ridge"]["referenceM"], 4),
            ]
            for v in (BASE, NEW):
                valley, ridge = a[v]["valley"], a[v]["ridge"]
                values.extend(
                    [
                        valley["false"],
                        sum(h["confirmedFalse"] for h in a[v]["atJoin"]),
                        valley["missed"],
                        valley["unsupported"],
                        round(ridge["continuousM"], 4),
                        round(ridge["drawnM"], 4),
                    ]
                )
            writer.writerow(values)


def report(tables, rows, detail):
    card, _ = panel.roster()
    sets = tables["sets"]
    all_sites, gables, valleys = (sets[k] for k in ("all", "gables", "realValleys"))
    a, b = (all_sites["automatic"][v] for v in (BASE, NEW))
    c, d = (all_sites["review"][v] for v in (BASE, NEW))
    changes = all_sites["automaticChange"]
    raw = tables["profileOnly"]["all"]
    confirmed = a["reference"]
    _, reference_gap, drawn_gap = detail
    with_returns = sum(r["laterPoints"] > 0 for r in rows.values())
    joins = [r for r in rows.values() if r["confirmedJoins"]]
    joins_with_false = sum(
        any(hit["confirmedFalse"] for hit in r["automatic"][NEW]["atJoin"]) for r in joins
    )
    drawings, refs = evaluation.datasets()
    missing_pairs = sum(
        not list(
            evaluation.old.model.facing_ends(
                drawings[r["id"]]["automatic"][BASE], refs[r["id"]]["g"]
            )
        )
        for r in joins
    )
    gable_graph = drawings[GABLE]["automatic"][BASE]
    (observed_join,) = [join for join in refs[GABLE]["physicalJoins"] if join["verified"]]
    # On the pictured roof the third predicted ridge follows the southeast crest.
    ridge = next(line for line in gable_graph["lines"] if line["id"] == "crest-ridge-3")
    actual_tip = np.asarray(observed_join["edge"][1])
    gap = np.linalg.norm(np.asarray(ridge["points"]) - actual_tip, axis=1).min() * refs[GABLE]["g"]
    lines = []
    for label, group in (
        ("All reserved sites", all_sites),
        ("Verified abutting gables", gables),
        ("Verified real valleys", valleys),
    ):
        old, new = (group["automatic"][v] for v in (BASE, NEW))
        misses = f"{old['missed']} → {new['missed']}" if old["reference"] else "—"
        lines.append(
            f"| {label} | {group['roofs']} | {old['false']} → {new['false']} | {misses} | {old['ridgeContinuousM']:.1f} → {new['ridgeContinuousM']:.1f} / {old['ridgeReferenceM']:.1f} m |"
        )
    report_text = f"""# Christchurch abutting gables and real valleys

The newer weights matched {b["matched"]} of {confirmed} independently verified valleys ({b["matched"] / confirmed:.1%}). The earlier weights matched {a["matched"]} ({a["matched"] / confirmed:.1%}). The {changes["gainedReferenceValleys"]} additional matches were on {len(changes["gainRoofs"])} roofs. Both versions covered {a["ridgeContinuousM"] / a["ridgeReferenceM"]:.1%} of the surveyed ridge length.

## Automatic drawings

| Cohort | Sites | Confirmed false valleys, earlier → newer | Missed verified valleys, earlier → newer | Ridge length covered, earlier → newer / reference |
|---|---:|---:|---:|---:|
{chr(10).join(lines)}

Both models labelled {a["gableMarks"]} of {gables["joins"]} verified gable steps. Each drew {a["falseAtGable"]} false valley lines directly at the joins on {joins_with_false} roofs. On {missing_pairs} of the {gables["roofs"]}, the gable check never found a pair of facing ridge ends to examine. On {GABLE}, the southeast ridge stops {gap:.1f} m short of the step. Both models draw two valleys there.

On {VALLEYS}, the newer weights extend a short valley and add its adjoining branch. The drawn ends are {drawn_gap:.2f} m apart, compared with {reference_gap:.2f} m between the reference ends. The ridge drawings were identical across all {all_sites["roofs"]} sites and totalled {a["ridgeDrawnM"]:,.1f} m each. The unverified valley predictions numbered {a["unsupported"]} earlier and {b["unsupported"]} newer.

![Aerial details of the two offset ridges on 2107512 and the two recovered valleys on 1938591, with the same crop for each drawing](comparison.jpg)

Including lower-confidence proposals takes missed valleys from {c["missed"]} with the earlier weights to {d["missed"]} with the newer weights. Confirmed false valleys rise from {c["false"]} to {d["false"]}. The earlier model remains the default. The next training target is following a ridge to the gable step before classifying the shadow there. Use separate training roofs and keep these sites for testing.

## How the test was judged

The roster was selected using footprints alone across {card["areas"]} unused Christchurch aerial tiles. The nearest test crop was {card["closestPriorCropM"]:.1f} m from a prior crop. Roof 1957307 was excluded. The earlier and newer weights each ran with the same gable check, using the 2025 aerial and the earlier survey data. The drawings were frozen before opening the 2024–25 laser flight. Both versions were also scored without the gable check.

Clean aerials and the later laser heights supplied the reference, with no human edits on this panel. A verified join required two offset crests and a repeated height jump. Of 14 visually proposed joins, {gables["joins"]} passed. A verified valley required both roof faces to slope down to a common seam. After a shadow on 2148533 exposed a weakness in the first height-profile check, the same two-face test was applied to the whole cohort. It retained {confirmed} of {raw["automatic"][BASE]["reference"]} possible valley references and verified {changes["gainedReferenceValleys"]} of {raw["automaticChange"]["gainedReferenceValleys"]} apparent gains. Both scoring passes are available below.

False counts include independently contradicted drawings and duplicates. Both the model and the reference process used the aerial seam finder, so a faint valley missed in the clean photo review can also be missing from the reference. Miss counts cover the verified seams. The dash means there was no independently verified valley on those five gable roofs. This shape-selected panel has no confirmed example of both forms on the same roof. The later flight had building returns on {with_returns} sites. Historical footprint 1956058 shows grass on the newer aerial, contributed two unresolved lines to each model and supplied no reference length.

[Per-roof measurements (CSV)](per-roof.csv) · [Both scoring passes and confidence levels](results.json) · [Blind photo observations](photo-observations.json) · [Fixed sample](roster.json)

Reproduce with `task property:roof-network:compare-unseen-gables`.

Imagery and elevations © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. [2025 aerial]({sources.PHOTO}) · [2020–21 laser flight]({sources.EARLIER}) · [Independent 2024–25 laser flight]({sources.LATER})
"""
    (panel.OUT / "README.md").write_text(report_text)


def main():
    evaluation.seal(1)
    evaluation.reference.freeze(1)
    tables = evaluation.old.bench.read(evaluation.TABLES)
    expected = {
        "drawings": evaluation.SEAL,
        "references": evaluation.reference.REGISTER,
        "perRoof": evaluation.RESULT,
        "continuityCheck": evaluation.surface.__file__,
    }
    if any(tables[key] != panel.src.digest(path) for key, path in expected.items()):
        raise ValueError("Report inputs differ from the scored evaluation")
    rows = {r["id"]: r for r in evaluation.saved(evaluation.RESULT)}
    if rows.keys() != panel.roster()[1].keys():
        raise ValueError("The per-site report does not match the reserved roster")
    detail = valley_detail(rows[VALLEYS])
    figure(rows, detail)
    export_rows(rows)
    report(tables, rows, detail)


if __name__ == "__main__":
    main()
