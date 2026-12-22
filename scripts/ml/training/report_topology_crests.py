"""Show the surveyed roof sections, the final automatic drawings and all comparison groups."""

import matplotlib
import numpy as np

from . import audit_topology_cases as diagnostic_audit
from . import check_crest_sections as confirm
from . import evaluate_topology_crests as run

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke

OUT = run.OUT
INK = "#24332f"
CREST = "#54ebe2"
SURVEY = "#fff4bf"
STEP = "#eeabeb"
OLD = "#f6a168"
HIP = "#b4c2f2"
SUBJECTS = (
    ("2039746", "Staggered gables"),
    ("2012118", "Ridge from hip to eave"),
    ("2149240", "Ridge between two hips"),
)


def stroke(ax, line, color, width=1.7, style="-"):
    ax.plot(
        *np.asarray(line).T,
        color=color,
        lw=width,
        ls=style,
        solid_capstyle="round",
        dash_capstyle="round",
        path_effects=[Stroke(linewidth=width + 1.1, foreground="#263234"), Normal()],
    )


def figure(rows, audit):
    flagged = {(r["building"], r["prior"]) for r in audit["parallelPairs"]}
    fig, axes = plt.subplots(len(SUBJECTS), 3, figsize=(11, 9.6), facecolor="#f6f5ee")
    for c, title in enumerate(("Independent survey", "Before · v26.2", "After · v27.1")):
        axes[0, c].set_title(title, fontsize=13, fontweight="bold", color=INK, pad=10)
    for row, (uid, name) in enumerate(SUBJECTS):
        ds = run.inputs_for(uid)
        im, roof, g, b, native = ds.inputs(uid)
        layers = confirm.layers(uid)
        a, b = layers["v26.2"]["automatic"], layers["v27.1"]["automatic"]
        new = [line for line in b["lines"] if line.get("source") == "measuredSurfaceCrest"]
        focus = np.concatenate([np.asarray(line["points"]) for line in new])
        ref = confirm.references()[uid]
        covered = rows[uid]["automatic"]
        delta = covered["v27.1"]["ridgeM"] - covered["v26.2"]["ridgeM"]
        extent = (focus.min(0) + focus.max(0)) * 0.5
        half = max(np.ptp(focus, axis=0).max() / 2 + 1.9 / g, 4.5 / g)
        sx, sy = (half * 1.15, half)
        for col, ax in enumerate(axes[row]):
            ax.imshow(native, extent=(-0.5, im.width - 0.5, im.height - 0.5, -0.5))
            if col == 0:
                for line in ref["refs"]["ridge"]:
                    stroke(ax, line, SURVEY, 2.0, (0, (2, 2)))
                for j in ref["physicalJoins"]:
                    if j["verified"]:
                        stroke(ax, j["edge"], STEP, 2.2, (0, (1, 2)))
            else:
                layer = a if col == 1 else b
                for line in sorted(
                    layer["lines"], key=lambda r: r.get("source") == "measuredSurfaceCrest"
                ):
                    color = {"ridge": CREST, "hip": HIP, "valley": OLD}.get(line["kind"])
                    if color:
                        stroke(
                            ax,
                            line["points"],
                            color,
                            2.2 if line.get("source") == "measuredSurfaceCrest" else 1.25,
                        )
                if col == 2:
                    for line in layer["lines"]:
                        if (uid, line["id"]) in flagged:
                            stroke(ax, line["points"], "#ff80b0", 2.1, (0, (2, 2)))
                for j in layer.get("gableAbutments", []):
                    if j.get("visibleJoinPoints"):
                        stroke(ax, j["visibleJoinPoints"], STEP, 2.2)
                for line in new if col == 2 else []:
                    for kind, point in zip(line["endTypes"], line["points"], strict=True):
                        if kind == "open":
                            ax.scatter(
                                *point,
                                s=46,
                                facecolors="none",
                                edgecolors="white",
                                linewidths=1.6,
                                zorder=6,
                            )
            ax.set_xlim(extent[0] - sx, extent[0] + sx)
            ax.set_ylim(extent[1] + sy, extent[1] - sy)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].text(
            0.03,
            0.035,
            f"{uid}  ·  {name}",
            transform=axes[row, 0].transAxes,
            color="white",
            fontsize=9,
            bbox=dict(facecolor="#182322", alpha=0.84, edgecolor="none", pad=3),
        )
        axes[row, 2].text(
            0.97,
            0.035,
            f"+{delta:.2f} m surveyed ridge covered",
            transform=axes[row, 2].transAxes,
            ha="right",
            color="white",
            fontsize=8.5,
            bbox=dict(facecolor="#182322", alpha=0.84, edgecolor="none", pad=3),
        )
    fig.legend(
        handles=[
            Line2D([0], [0], color=c, lw=2.7, label=k)
            for c, k in ((CREST, "Ridge"), (HIP, "Hip"), (OLD, "Valley"), (STEP, "Gable step"))
        ]
        + [
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="none",
                color=INK,
                lw=0,
                label="Endpoint to review",
            ),
            Line2D([0], [0], color="#cf437f", linestyle=":", lw=2.4, label="Parallel to review"),
        ],
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.022),
    )
    fig.subplots_adjust(
        left=0.025, right=0.975, top=0.955, bottom=0.084, wspace=0.021, hspace=0.045
    )
    fig.savefig(OUT / "comparison.jpg", dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


def row(label, group, tier="automatic"):
    a, b = (group[tier][v] for v in ("v26.2", "v27.1"))
    return (
        f"| {label} | {a['ridgeM']:,.2f} → {b['ridgeM']:,.2f} / {a['ridgeReferenceM']:,.2f} m "
        f"| {a['ridgeMissed']} → {b['ridgeMissed']} | {a['ridgeFalse']} → {b['ridgeFalse']} "
        f"| {a['missed']} → {b['missed']} | {a['false']} → {b['false']} | {a['doubleRidge']} → {b['doubleRidge']} |"
    )


def report():
    totals = run.old.read(confirm.RESULTS)["sets"]
    rows = {r["id"]: r for r in run.saved(confirm.ROWS)}
    first = run.old.read(run.RESULTS)["sets"]
    audit = diagnostic_audit.audit()
    figure(rows, audit)
    diagnostic = next(r for r in run.saved(run.ROWS) if r["id"] == run.TARGET)["automatic"]
    tip = diagnostic["edits"][0]["stepTipErrorsM"]
    lengths = [r["lengthM"] for r in diagnostic["added"]]
    all_group = totals["all290"]
    grade = next(r for r in rows["2077005"]["automatic"]["withheld"] if r["laterType"] == 2)[
        "evidence"
    ]["grade"]
    flat = next(r for r in rows["5145954"]["automatic"]["withheld"] if r["laterType"] == 0)[
        "evidence"
    ]
    review = all_group["review"]
    new = totals["additional36"]["automatic"]
    confirmed = all_group["automatic"]["added"]
    total_proposed = sum(confirmed.values())
    n_confirmed = confirmed.get("reference", 0) + confirmed.get("survey_ridge", 0)
    table = "\n".join(
        row(title, totals[group])
        for title, group in (
            ("2039746 · diagnostic", "diagnostic"),
            ("Other 199 previous roofs", "other199"),
            ("54 first tested with v27", "first54"),
            ("36 first tested with v27.1", "additional36"),
            ("All 290 roofs", "all290"),
        )
    )
    d = rows["2039746"]["automatic"]["v27.1"]
    document = f"""# Missing ridges on stepped gables and hipped roofs

The v27.1 automatic tracer can start from the intersection of two measured roof slopes when the existing drawing has no ridge there. It distinguishes a level ridge ending at an eave, a ridge ending where hips meet, and two ridges meeting opposite ends of a gable step.

![Paired Christchurch roof drawings and independent survey references](comparison.jpg)

## Accuracy against an independent laser flight

| Roofs | Surveyed ridge covered / available | Missed ridges | False ridges | Missed valleys | False valleys | Double ridges |
|---|---:|---:|---:|---:|---:|---:|
{table}

Counts compare the automatic drawings from v26.2 and v27.1. Each missed line is a surveyed reference without a one-to-one match. Covered length counts the union of matching portions and can credit a surveyed section of a longer real ridge. The reference set contains {all_group["referenceRidges"]} ridges and {all_group["automatic"]["v27.1"]["referenceValleys"]} verified valleys. An unmatched line with inconclusive heights is recorded separately from a confirmed false line. The double-ridge column counts predictions assigned to the same reference. A separate check flags closely spaced parallel lines even when the older line lies outside the reference matching band. [Per-roof measurements for all three versions and both confidence levels](confirmation/per-roof.csv) · [Totals and uncertainty counts](confirmation/results.json)

## What changed on individual roofs

- **2039746, staggered gables.** V26.2 drew neither ridge at the step. V27.1 draws {lengths[0]:.2f} m and {lengths[1]:.2f} m and connects both to the photographed step. The tips are {tip[0]:.2f} m and {tip[1]:.2f} m from their surveyed positions. The drawing covers {d["ridgeM"]:.2f} of {d["ridgeReferenceM"]:.2f} m of independent reference. Each surveyed section is 4.65 m long. The longer ridge passes the later height check, but a 4.65 m section covers less than half of it, so one strict miss remains. The step is attached at both ends. The outer end of the longer ridge beside the courtyard still needs a human check. The removed crossing valley was unresolved in the independent flight and earns no false-valley credit.
- **2012118, a roof with an inward corner.** The missing ridge runs from the hip junction to the eave. It adds {rows["2012118"]["automatic"]["v27.1"]["ridgeM"] - rows["2012118"]["automatic"]["v26.2"]["ridgeM"]:.2f} m of independently measured ridge coverage.
- **2149240, a hipped roof.** The new ridge ends between two sloping hips. Its recovered surveyed length is {rows["2149240"]["automatic"]["v27.1"]["ridgeM"] - rows["2149240"]["automatic"]["v26.2"]["ridgeM"]:.2f} m.
- **2077005 and 5145954.** The first v27 drawing called a sloping hip and a line on a single roof face ridges. On the hip, the finished line changes height by {abs(grade):.2f} m per metre. On the single face, only {flat["crestStations"]} of {flat["observed"]} cross-sections supports a crest. V27.1 withholds both and retains the proposed geometry and evidence for review. The independent flight identifies the first as a hip and the second as a plane.

## Parallel lines and remaining misses

Two automatic drawings contain a new crest running alongside an older ridge. The tracer now flags both pairs for review from the earlier flight alone. On **2149240**, the two lines are 1.35 m apart and the old line has two attached hips. On **2141158**, they are 1.49 m apart. In both cases, the later survey also favours the new crest and places the old line on one roof face. The comparison shows the older line on 2149240 in dashed pink. Review the adjoining geometry before moving those junctions. These two flags are a post-comparison diagnostic and do not change the scores. [Parallel pairs and individual missed ridges](case-audit.json)

Of the 35 strict misses on the final 36 roofs, {audit["confirmedMissesByFootprint"]["offset"]} occur on offset footprints. Across the 35, {audit["missedRidgeCoverage"]["less_than_10_percent"]} have less than 10% of their length drawn and {audit["missedRidgeCoverage"]["at_least_90_percent"]} have at least 90% drawn. **2045246** has four missed ridges and zero of its 15.5 m of surveyed ridge drawn. The earlier flight supports all four at seven sample positions each. The detector proposed zero raw crests there. The 7.84 m ridge lies 42° from the nearest direction searched from the footprint. The other three are 2.22–2.74 m long. This is a failure to generate candidates before the weights can score them.

## Training, confirmation and remaining work

The new ridge weights use 12 features from the original aerial and the earlier laser flight. They were fitted on 91 roofs using 329 positive and 956 negative examples. A separate 37-roof calibration set supplied the acceptance threshold. The calibration classifier accepted 120 of 131 labelled positives and 11 negatives. At inference, both measured roof slopes must support a crest. The tracer locates its two ends and checks the complete line for conflicting geometry. It records an open endpoint if a paired gable's outer termination remains uncertain. A second check on standalone ridges samples the drawn position at seven stations and withholds a sloping crest, a single plane, or a line with too few supporting sections.

The original comparison covered 200 earlier roofs and 54 additional roofs on {len(run.panel.roster()[0]["imagery"])} unused aerial tiles. The first v27 recovered {first["all254"]["automatic"]["v27"]["ridgeM"] - first["all254"]["automatic"]["v26.2"]["ridgeM"]:.2f} m, with two additional false ridges. Those failures informed v27.1. A further 36 roofs were reserved on {len(confirm.panel.roster()[0]["imagery"])} different tiles, at least {confirm.panel.roster()[0]["clearanceM"]:.0f} m from the previous windows. All three drawings were frozen on those roofs before fetching the later survey. Each new panel contains equal numbers of rectangular, offset and deeply indented footprints. These are footprint groups. Roof styles were read from the measured slopes. [First drawing seal](drawing-seal.json) · [Confirmation drawing seal](confirmation/drawing-seal.json) · [Confirmation roster](confirmation/roster.json)

The final automatic drawing adds {total_proposed} ridges across all 290 roofs. Of those, {n_confirmed} match a registered line or are independently classified as ridges by the later flight, {confirmed.get("unresolved", 0)} are unresolved and {sum(confirmed.get(k, 0) for k in ("hip", "plane", "valley"))} are contradicted. On the final 36, {new["gainRoofs"]} roofs gain measured ridge length and {new["lossRoofs"]} lose it. In the lower-confidence review layer across all 290 roofs, ridge length covered is {review["v26.2"]["ridgeM"]:,.2f} → {review["v27.1"]["ridgeM"]:,.2f} m, false ridges are {review["v26.2"]["ridgeFalse"]} → {review["v27.1"]["ridgeFalse"]}, and double ridges are {review["v26.2"]["doubleRidge"]} → {review["v27.1"]["doubleRidge"]}. These are survey comparisons in Christchurch. Mooroolbark human-edit accuracy was not measured in this run.

V27.1 is opt-in. Run a roof with `task property:roof-network:trace-height-ridges CLI_ARGS="2039746 --version v27.1"`. Reproduce the comparison with `task property:roof-network:evaluate-unseeded-ridges`.

Imagery and elevation data © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. [Christchurch aerial photos, 2025](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [Earlier laser flight, 2020–21](https://data.linz.govt.nz/layer/d3W4HggwsqdVL7R/canterbury-christchurch-lidar-point-cloud-2020-2021/) · [Independent laser flight, 2024–25](https://data.linz.govt.nz/layer/d3Wpd6gJGx22xgb/canterbury-christchurch-lidar-point-cloud-2024-2025/)
"""
    (OUT / "README.md").write_text(document)


if __name__ == "__main__":
    report()
