"""Render the source aerials, measured gaps and paired held-out scores for the endpoint model."""

import csv

import matplotlib
import numpy as np

from . import check_gable_terminal_bearing as final
from . import check_shortened_valleys as shortened
from . import report_gable_abutments as sources
from . import report_gable_valley_roofs as first

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke

ev = final.base
OUT = ev.data.OUT
VERSIONS = ("v23.1", "v24.1", "v25.1")
GABLE, VALLEYS = "2107512", "1938591"


def chosen(d, delta, uid, version):
    if version == "v25.1":
        return delta.get(uid, {}).get("automatic", d[uid]["automatic"]["v25"])
    return d[uid]["automatic"][version]


def case_metrics(drawings, delta, refs, rows):
    ref = next(j for j in refs[GABLE]["physicalJoins"] if j["verified"])
    valley_refs = [
        np.asarray(refs[VALLEYS]["refs"]["valley"][k]) * refs[VALLEYS]["g"] for k in (1, 2)
    ]
    a, b = valley_refs
    i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
    centre = (a[i] + b[j]) / 2
    cases = {GABLE: {}, VALLEYS: dict(referenceTipGapM=float(np.linalg.norm(a[i] - b[j])))}
    for v in VERSIONS:
        lines = {line["id"]: line for line in chosen(drawings, delta, GABLE, v)["lines"]}
        g = refs[GABLE]["g"]
        tips = []
        for k, end, point in (
            ("crest-ridge-2", 1, ref["edge"][0]),
            ("crest-ridge-3", 0, ref["edge"][1]),
        ):
            p = np.asarray(lines[k]["points"]) * g
            tips.append(
                dict(
                    lengthM=float(np.linalg.norm(p[1] - p[0])),
                    errorM=float(np.linalg.norm(p[end] - np.asarray(point) * g)),
                )
            )
        m = rows[GABLE]["automatic"][v]
        cases[GABLE][v] = dict(
            northwest=tips[0], southeast=tips[1], falseAtStep=m["atJoin"], coveredRidgeM=m["ridgeM"]
        )
        lines = {line["id"]: line for line in chosen(drawings, delta, VALLEYS, v)["lines"]}
        met = dict(
            branchesPresent=int("direct-valley-1" in lines)
            + int("weighted-valley-ab0debf1ed68" in lines)
        )
        if met["branchesPresent"] == 2:
            a, b = [
                np.asarray(lines[k]["points"]) * refs[VALLEYS]["g"]
                for k in ("direct-valley-1", "weighted-valley-ab0debf1ed68")
            ]
            i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
            met["gapM"] = float(np.linalg.norm(a[i] - b[j]))
            if met["gapM"] < 0.02:
                met["nodeErrorM"] = float(np.linalg.norm(a[i] - centre))
        cases[VALLEYS][v] = met
    return cases


def aerials(drawings, delta, refs, cases):
    fig = plt.figure(figsize=(13.4, 7.85), facecolor="#f6f6f1")
    fig.text(0.03, 0.947, "Where the roof lines meet", color=first.INK, fontsize=22, weight="bold")
    for col, title in enumerate(
        (
            "Independent reference",
            "Earlier model · v23.1",
            "Valley weights · v24.1",
            "Trained endpoints · v25.1",
        )
    ):
        fig.text(0.03 + col * 0.24, 0.876, title, fontsize=11, weight="bold", color=first.INK)
    for k, uid in enumerate((GABLE, VALLEYS)):
        im, _, g, _, original = ev.data.previous.inputs(uid)
        y = 0.571 - 0.361 * k
        if uid == GABLE:
            join = next(j for j in refs[uid]["physicalJoins"] if j["verified"])
            earlier = chosen(drawings, delta, uid, "v23.1")
            southeast = next(r for r in earlier["lines"] if r["id"] == "crest-ridge-3")
            focus = np.vstack([join["edge"], southeast["points"][0]])
            before, after = (cases[uid][v]["southeast"] for v in (VERSIONS[0], VERSIONS[-1]))
            caption = f"{uid}   The southeast ridge ends {before['errorM']:.2f} m from the surveyed step in v23.1 and {after['errorM']:.2f} m away in v25.1. Both shadow lines are removed."
            margin = 1.95 / g
        else:
            truth = [refs[uid]["refs"]["valley"][i] for i in (1, 2)]
            focus = np.array(truth).reshape(-1, 2)
            earlier_gap = cases[uid]["v24.1"]["gapM"]
            caption = f"{uid}   The earlier model misses one arm. The valley weights leave a {earlier_gap:.2f} m gap. The trained endpoints meet at one vertex."
            margin = 1.0 / g
        centre = (focus.min(0) + focus.max(0)) / 2
        height = max(np.ptp(focus[:, 1]) / 2 + margin, (np.ptp(focus[:, 0]) / 2 + margin) / 1.6)
        width = 1.6 * height
        left, right = centre[0] - width, centre[0] + width
        top, bottom = centre[1] - height, centre[1] + height
        for col, v in enumerate((None, *VERSIONS)):
            ax = fig.add_axes([0.03 + 0.24 * col, y, 0.23, 0.255])
            ax.imshow(
                original,
                extent=(-0.5, im.width - 0.5, im.height - 0.5, -0.5),
                interpolation="nearest",
            )
            ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
            ax.axis("off")
            if v is None:
                if uid == GABLE:
                    for p in join["ridges"]:
                        first.stroke(ax, p, "crest")
                    first.stroke(ax, join["edge"], "join")
                else:
                    for p in truth:
                        first.stroke(ax, p, "trough")
                x, ybar = left + 0.05 * (right - left), bottom - 0.075 * (bottom - top)
                ax.plot(
                    [x, x + 2 / g],
                    [ybar, ybar],
                    lw=2.1,
                    color="white",
                    path_effects=[Stroke(linewidth=3.3, foreground=first.INK), Normal()],
                )
                ax.annotate(
                    "2 m",
                    (x, ybar),
                    xytext=(0, 4),
                    textcoords="offset points",
                    fontsize=8,
                    color="white",
                    path_effects=[Stroke(linewidth=1.8, foreground=first.INK), Normal()],
                )
            else:
                layer = chosen(drawings, delta, uid, v)
                for r in layer["lines"]:
                    if uid == GABLE:
                        if r["kind"] == "ridge":
                            first.stroke(ax, r["points"], "crest")
                        elif r["id"] in {"direct-valley-1", "recovered-valley-83"}:
                            first.stroke(ax, r["points"], "false")
                    elif r["id"] in {"direct-valley-1", "weighted-valley-ab0debf1ed68"}:
                        first.stroke(ax, r["points"], "valley")
                if uid == GABLE:
                    for j in layer["gableAbutments"]:
                        first.stroke(ax, j["visibleJoinPoints"], "join")
                elif v == "v25.1":
                    p = next(r for r in layer["lines"] if r["id"] == "direct-valley-1")["points"][1]
                    ax.plot(
                        *p,
                        "o",
                        ms=5.8,
                        markeredgecolor=first.INK,
                        markerfacecolor="#ffe5a0",
                        markeredgewidth=1.0,
                    )
        fig.text(0.03, y - 0.032, caption, color=first.INK, fontsize=10.5)
    handles = [
        Line2D([], [], color=c, ls=s, lw=2.3)
        for c, s in (
            ("#26796e", "-"),
            ("#43554d", ":"),
            ("#13879b", ":"),
            ("#ad7013", "-"),
            ("#c74932", "-"),
        )
    ]
    fig.legend(
        handles,
        ["Ridge", "Gable step", "Verified valley", "Model valley", "False valley at step"],
        ncol=5,
        loc="lower left",
        bbox_to_anchor=(0.022, 0.075),
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.03,
        0.046,
        "Original 2025 Christchurch aerial  ·  Imagery © Toitū Te Whenua LINZ, CC BY 4.0",
        fontsize=8.5,
        color="#4a6054",
    )
    fig.savefig(OUT / "comparison.jpg", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def table_csv(rows):
    columns = (
        "false",
        "missed",
        "atJoin",
        "unresolved",
        "ridgeM",
        "ridgeDrawnM",
        "ridgeFalse",
        "doubleRidge",
        "valleyM",
    )
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "building_id",
                "cohort",
                "imagery_tile",
                "confidence",
                "later_building_returns",
                "verified_gables",
                "verified_valleys",
                "surveyed_ridge_m",
                *(v + "_" + key for v in VERSIONS for key in columns),
            ]
        )
        for uid, r in sorted(rows.items()):
            for tier in ev.previous.TIERS:
                earlier = r[tier][VERSIONS[0]]
                writer.writerow(
                    [
                        uid,
                        "diagnostic" if uid in ev.TARGETS else r["group"],
                        r["tile"],
                        tier,
                        r["laterReturns"],
                        r["joins"],
                        earlier["referenceValleys"],
                        round(earlier["ridgeReferenceM"], 4),
                        *(round(r[tier][v][key], 4) for v in VERSIONS for key in columns),
                    ]
                )


def report(scores, cases, rows, stress):
    sets = scores["sets"]
    sg, sv = cases[GABLE], cases[VALLEYS]
    old, new = sg["v23.1"], sg["v25.1"]
    data = ev.saved(ev.fit.EVIDENCE)
    tr, cal = [
        sum(bool(r["samples"]) for r in data if r["validation"] == check) for check in (False, True)
    ]
    test = sets["heldout150"]["automatic"]
    review = sets["heldout150"]["review"]
    result_rows = []
    for group, label in (
        ("replay120", "Original 120, including both diagnostic roofs"),
        ("other118", "Other 118 from the original panel"),
        ("fresh32", "32 first-time confirmation roofs"),
        ("heldout150", "All 150 outside the diagnostic pair"),
    ):
        d = sets[group]["automatic"]
        for v in VERSIONS:
            m = d[v]
            result_rows.append(
                f"| {label if v == VERSIONS[0] else ''} | {v} | {m['false']} | {m['missed']} / {m['referenceValleys']} | {m['ridgeM']:.1f} / {m['ridgeReferenceM']:.1f} m |"
            )
    secondary = stress["cases"]
    confirmed = next(
        e for e in rows["5153004"]["automatic"]["v25.1"]["edits"] if e["kind"] == "valley_junction"
    )
    pending = next(
        e for e in rows["1973599"]["automatic"]["v25.1"]["edits"] if e["kind"] == "valley_junction"
    )
    text = f"""# Christchurch ridge ends and valley junctions

On 2107512, the southeast ridge grew from {old["southeast"]["lengthM"]:.2f} m to {new["southeast"]["lengthM"]:.2f} m. Its tip is {new["southeast"]["errorM"]:.2f} m from the surveyed gable step, down from {old["southeast"]["errorM"]:.2f} m. The northwest tip is {new["northwest"]["errorM"]:.2f} m from its surveyed endpoint. Both ridges now terminate on the drawn step. The two valley lines tracing its shadow were removed at both confidence levels. Across this roof, two false valleys elsewhere still remain.

On 1938591, v23.1 drew one of the two arms. V24.1 drew both with a {sv["v24.1"]["gapM"]:.2f} m gap. V25.1 gives them one shared vertex, {sv["v25.1"]["nodeErrorM"]:.2f} m from the midpoint of the independently traced ends. The reference ends were {sv["referenceTipGapM"]:.2f} m apart.

![Independent laser-verified roof lines, the two previous drawings and the final trained endpoints](comparison.jpg)

## Automatic drawings

| Cohort | Model | Confirmed false valleys | Missed / verified valleys | Surveyed ridge length covered |
|---|---|---:|---:|---:|
{chr(10).join(result_rows)}

Outside the two diagnostic roofs, the reduction in false lines and misses against v23.1 comes from the v24.1 valley weights. The endpoint change added {test["v25.1"]["valleyM"] - test["v24.1"]["valleyM"]:.2f} m of verified valley coverage there. Ridge length covered stayed at {test["v25.1"]["ridgeM"]:.1f} m and both models drew {test["v25.1"]["ridgeDrawnM"]:,.1f} m of ridge. Both had {test["v25.1"]["doubleRidge"]} ridge pairs matching the same surveyed crest. The unresolved valley counts were {test["v23.1"]["unresolved"]} and {test["v25.1"]["unresolved"]}. Including lower-confidence proposals, false valleys rose from {review["v23.1"]["false"]} to {review["v25.1"]["false"]} and misses fell from {review["v23.1"]["missed"]} to {review["v25.1"]["missed"]} on these 150 roofs.

On 5153004 the model closed a {confirmed["beforeGapM"]:.2f} m gap within {confirmed["nodeErrorM"]:.2f} m of the survey junction. This was the only eligible held-out roof for the additional shortening test. After clipping 0.5 m and 1.0 m from each arm, {sum(r["restored"] for r in secondary)} of {len(secondary)} trials recovered the node. On fresh roof 1973599 a {pending["beforeGapM"]:.2f} m gap closed, but the later survey verified only one arm. That join needs a human check. The false shadows at 2148513 and 2148533 remain. None of the 32 fresh roofs had an independently confirmed abutting-gable join.

## Training and verification

Separate Christchurch tiles supplied {tr} roofs with usable fitting examples and {cal} with usable calibration examples. The two earlier-survey classifiers learned from whole creases, deliberately shortened creases and samples extending beyond a visible end. Their labels came from the later laser flight on those separate roofs. At inference, a ridge requires a continuous crest leading to a photographed, measured height step. Two valley arms can share a vertex when their directions, photograph and earlier heights support the same corner.

The new confirmation area was {ev.data.roster()[0]["clearanceSplitM"] / 1000:.1f} km from the new training area. The 32 fresh predictions were frozen before opening their later flight. A diagnostic recheck on 2107512 then favoured the observed bearing of the final ridge fragment. Its automatic drawing was the only change across the 152 sites. The full set of first-time confirmation drawings matched the frozen run. References use aerial and laser evidence. The counts cover independently measurable lines. There are no new human edits in this test.

The surveyed tracer exposes v25.1 with `task property:roof-network:trace-height-ridges CLI_ARGS="2107512 --version v25.1"`. V23.1 remains the default on the registered surveyed roofs. Reproduce the full comparison with `task property:roof-network:evaluate-surveyed-endpoints`.

[Per-roof results for both confidence levels](per-roof.csv) · [Case measurements](case-measurements.json) · [Panel totals](final-results.json) · [Shortening tests](shortened-valleys.json)

Imagery and elevations © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. [2025 aerial]({sources.PHOTO}) · [2020–21 laser flight]({sources.EARLIER}) · [Independent 2024–25 laser flight]({sources.LATER})
"""
    (OUT / "README.md").write_text(text)


def main():
    scores = ev.bench.read(final.SCORES)
    if (
        scores["perRoof"] != ev.digest(final.ROWS)
        or scores["seal"] != ev.digest(final.SEAL)
        or ev.bench.read(final.SEAL)["changedDrawings"] != ev.digest(final.CHANGED)
    ):
        raise ValueError("Endpoint report differs from the scored drawings")
    d, refs, _, _ = ev.sources()
    delta = ev.saved(final.CHANGED)
    for uid, drawing in d.items():
        for tier in ev.previous.TIERS:
            layer = delta.get(uid, {}).get(tier, drawing[tier]["v25"])
            lines = {line["id"]: line["points"] for line in layer["lines"]}
            for join in layer["gableAbutments"]:
                if join["evidence"] == "surveyed_endpoint_completion" and any(
                    tip not in lines[ridge]
                    for tip, ridge in zip(join["visibleJoinPoints"], join["ridges"], strict=True)
                ):
                    raise ValueError(f"A gable endpoint is detached on {uid}")
            for edit in layer["endpointCompletionEdits"]:
                if edit["method"] == "valley_junction":
                    a, b = (lines[row["after"]["id"]] for row in edit["lines"])
                    if not set(map(tuple, a)).intersection(map(tuple, b)):
                        raise ValueError(f"The two valley arms do not share a vertex on {uid}")
    rows = {r["id"]: r for r in ev.saved(final.ROWS)}
    cases = case_metrics(d, delta, refs, rows)
    ev.atomic_json(OUT / "case-measurements.json", cases)
    aerials(d, delta, refs, cases)
    table_csv(rows)
    report(scores, cases, rows, ev.bench.read(shortened.OUTPUT))


if __name__ == "__main__":
    main()
