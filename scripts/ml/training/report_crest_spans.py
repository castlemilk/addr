"""Reproduce the two-flight endpoint survey and illustrate the seven shared-crest decisions."""

from functools import cache

import cv2
import matplotlib
import numpy as np
import rasterio
from rasterio.windows import Window

from .. import roof_crest_spans as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json, atomic_text
from . import christchurch_roof_returns as raw
from . import evaluate_crest_spans as score
from . import reserve_span_roofs as fresh
from . import roof_return_judge_data as newer
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .report_point_folds import LINKS, table
from .trace_height_ridges import inputs

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

solver = model.solver
NAMED = "2030776"
FLIGHTS = ("2020–21", "2024–25")
TEAL, ORANGE, BLUE = "#007964", "#aa4926", "#28669d"
ON_DARK = ("#57f1d0", "#ffa577", "#7fc6ff")
PAIR_NOTES = {
    ("1988122", "crest-ridge-1"): (
        "Human check",
        "The later flight shows one crest ending before the extra stroke continues down a sloping face. The older flight has only 46 building returns across the buffered primary line. It cannot fix the endpoint reliably.",
    ),
    ("1992336", "crest-ridge-1"): (
        "Corrected",
        "Two wings have laterally offset crests. Both flights support one crest on each wing. The correction keeps both and removes the stroke that ran across the step.",
    ),
    ("2027695", "crest-ridge-1"): (
        "Corrected",
        "Both flights show a single crest on this wing. Kept the 6.58 m connected ridge.",
    ),
    ("2027695", "crest-ridge-4"): (
        "Corrected",
        "Both flights show a single crest on the other wing. Kept the 5.67 m ridge on its own roof faces.",
    ),
    ("2047899", "crest-ridge-1"): (
        "Corrected",
        "One 8.34 m ridge follows the photographed crest. The adjoining valley still ends on it.",
    ),
    ("2127610", "crest-ridge-2"): (
        "Corrected",
        "One 5.92 m ridge joins the hips and valley. Both flights show the same pair of falling faces.",
    ),
    ("5161375", "wing-ridge-1"): (
        "Human check",
        "Both flights show one lower crest ending at a rise of about 1.7 m. Moving the short valley to that crest changes its direction by about 12°. The upper junction needs a human mark.",
    ),
}


@cache
def source(uid):
    reg, roster = fresh.prior.roster()
    row = next((r for r in roster if r["id"] == uid), None)
    early_register, late_register = raw.REGISTER, newer.REGISTER
    if row is None:
        reg, roster = fresh.roster()
        row = next(r for r in roster if r["id"] == uid)
        early_register, late_register = fresh.EARLY, fresh.LATE
    path = fresh.prior.previous.registered_path(row["tile"], reg["imagery"][row["tile"]])
    with rasterio.open(path) as ds:
        original = ds.read((1, 2, 3), window=Window(*row["window"])).transpose(1, 2, 0)
    im, roof, g, bounds = inputs(uid)
    c = cases.case(uid, "diagnostic", im, roof, g, bounds)
    xyz = raw.points(uid, bounds, g, register=early_register)
    frames = [
        solver.Roof(im, roof, g, cloud)
        for cloud in (xyz, newer.points(uid, bounds, g, register=late_register))
    ]
    v20 = model.parent.parent.predict(im, roof, g, c.history)
    v21 = model.parent.apply(v20, roof, g, xyz, im)
    v22 = model.apply(im, roof, g, v21, xyz)
    drawings = [{r["id"]: r for r in graph["reviewCrests"]["lines"]} for graph in (v20, v21, v22)]
    return original, im, g, c, frames, drawings, v22["reviewCrests"]["crestSpanEdits"]


def metric_line(row, g):
    return np.asarray(row["points"]) * g


def physical_ends(span):
    return (
        span.line[0]
        + np.asarray(span.bounds)[:, None] * span.unit
        + span.facets.offset * span.normal
    )


def named_audit(record):
    _, _, g, case, frames, drawings, edits = source(NAMED)
    assert edits == record["edits"]["review"]
    edit = next(e for e in edits if e["method"] == "check_endpoints")
    old, fixed = [metric_line(d[edit["kept"]], g) for d in drawings[1:]]
    u, length = solver.geometry.unit(old)

    def project(pts):
        return np.round((pts - old[0]) @ u, 4).tolist()

    native = np.asarray(edit["photoLineM"])
    truth = (np.asarray(case.references()["ridge"]) * g).tolist()
    historic = []
    for gr in drawings:
        rows = [r for r in gr.values() if r["kind"] == "ridge"]
        lines = [metric_line(r, g).tolist() for r in rows]
        historic.append(
            [
                dict(
                    id=rows[j]["id"],
                    drawnM=solver.geometry.unit(np.asarray(lines[j]))[1],
                    referenceM=solver.geometry.unit(np.asarray(truth[i]))[1],
                    creditedM=coverage([truth[i]], [lines[j]])["human"]["matchedM"],
                )
                for i, j in line_match_pairs(truth, lines)
            ]
        )
    result = dict(
        building=NAMED,
        axisOrigin="Southwest tip of v21 upper ridge, projected northeast in image metres",
        gridMatches=dict(zip(("v20.1", "v21", "v22"), historic, strict=True)),
        v21DrawnM=length,
        v22DrawnM=solver.geometry.unit(fixed)[1],
        v21Ends=project(old),
        v22Ends=project(fixed),
        flights={},
    )
    for flight, frame in zip(FLIGHTS, frames, strict=True):
        i = next(i for i, p in enumerate(frame.native) if np.allclose(p, native))
        span = frame.profile(i)
        shift = solver.optics_offset(
            frame.anchors_for_shift(), native, span.normal, span.facets.offset
        )
        if shift is None or not all(span.stopped):
            raise ValueError("No independent registration or endpoint stop")
        truth_ends = physical_ends(span)
        measured = {}
        for version, p in (("v21", old), ("v22", fixed)):
            m = coverage([truth_ends], [p + shift])
            measured[version] = dict(
                coveredM=m["human"]["matchedM"],
                unsupportedDrawingM=m["proposed"]["totalM"] - m["proposed"]["matchedM"],
                endpointDistanceM=np.linalg.norm((p + shift) - truth_ends, axis=1).tolist(),
            )
        result["flights"][flight] = dict(
            survey=span.describe(),
            correctionXY_M=shift.tolist(),
            crestLengthM=float(np.ptp(span.bounds)),
            measuredEndsM=truth_ends.tolist(),
            photoFrameEnds=project(truth_ends - shift),
            lowerCrestMedianM=lower_height(frame, old, u),
            comparisons=measured,
        )
    return result


def lower_height(frame, p, u):
    n = np.array([-u[1], u[0]])
    d = frame.points[:, :2] - p[0]
    # The visible lower crest sits southwest of the old start. Use the top
    # returns near its centre and avoid either pitched face.
    valid = (d @ u > -3.2) & (d @ u < -1.3) & (abs(d @ n + 0.56) < 0.19)
    return float(np.median(frame.points[valid, 2]))


def review_pairs(records):
    rows = []
    for uid, r in records.items():
        if r["split"] != "replay":
            continue
        for ids in r["dense"]["review"]["beforeShared"]:
            _, _, g, _, frames, drawings, edits = source(uid)
            if edits != r["edits"]["review"]:
                raise ValueError("The drawings do not match the evaluation")
            a, b = [metric_line(drawings[1][k], g) for k in ids]
            status, note = PAIR_NOTES[(uid, ids[0])]
            remains = ids in r["dense"]["review"]["afterShared"]
            if remains != (status == "Human check"):
                raise ValueError("Review status differs from the scored drawing")
            detail = dict(
                building=uid,
                lines=ids,
                decision=status,
                reason=note,
                distanceAcrossSharedPartM=solver.shared_span(a, b)[2],
                flights={},
            )
            for flight, frame in zip(FLIGHTS, frames, strict=True):
                picked = solver.choose(frame, a, b)
                u, length = solver.geometry.unit(a)
                d = frame.points[:, :2] - a[0]
                swath = (
                    (d @ u > -0.5)
                    & (d @ u < length + 0.5)
                    & (abs(d @ np.array([-u[1], u[0]])) < 1.5)
                )
                detail["flights"][flight] = dict(
                    buildingReturnsInPrimarySwath=int(swath.sum()),
                    supportedSharedSpan=picked[1].describe() if picked else None,
                )
            rows.append(detail)
    if len(rows) != 7:
        raise ValueError("Expected all seven pairs")
    return rows


def unseen_endpoints(records):
    details = {}
    for uid, line in (("1965267", "detail-ridge-14"), ("5162145", "crest-ridge-1")):
        _, _, g, _, frames, _, edits = source(uid)
        if edits != records[uid]["edits"]["review"]:
            raise ValueError("Endpoint audit differs from the frozen test drawing")
        edit = next(
            e for e in edits if e["kept"] == line and e["before"]["points"] != e["after"]["points"]
        )
        a, b = [metric_line(edit[k], g) for k in ("before", "after")]
        p = np.asarray(edit["photoLineM"])
        profiles = {}
        for name, frame in zip(FLIGHTS, frames, strict=True):
            i = next(i for i, v in enumerate(frame.native) if np.allclose(v, p))
            span = frame.profile(i)
            profiles[name] = span.describe() if span else None
        details[uid] = dict(
            id=line,
            moveM=np.linalg.norm(a - b, axis=1).tolist(),
            oldM=solver.geometry.unit(a)[1],
            correctedM=solver.geometry.unit(b)[1],
            photoLineM=solver.geometry.unit(p)[1],
            surveys=profiles,
        )
    return details


def crop(ax, uid, points, margin=1.35):
    photo, im, g, *_ = source(uid)
    lo, hi = points.min(0), points.max(0)
    half = max(2.65, np.max(hi - lo) * 0.5 + margin)
    mid = (hi + lo) / 2
    ax.imshow(
        photo,
        extent=(-g / 2, (im.width - 0.5) * g, (im.height - 0.5) * g, -g / 2),
        interpolation="nearest",
    )
    ax.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] + half, mid[1] - half))
    ax.axis("off")


def stroke(ax, p, colour, *, dashed=False):
    style = "--" if dashed else "-"
    ax.plot(*p.T, color="#183438", lw=3.3, ls=style, alpha=0.85)
    ax.plot(*p.T, color=colour, lw=1.8, ls=style)
    ax.scatter(*p.T, s=13, facecolors=colour, edgecolors="#193034", linewidths=0.55, zorder=5)


def legend(colours, labels):
    return [
        Line2D([0], [0], color=c, lw=2.7, label=v) for c, v in zip(colours, labels, strict=True)
    ]


def illustrate_named(audit):
    _, _, g, _, _, ds, _ = source(NAMED)
    old, new = (metric_line(r["wing-ridge-1"], g) for r in ds[1:])
    lower, hip = (metric_line(ds[2][q], g) for q in ("crest-ridge-2", "crest-hip-1"))
    fig = plt.figure(figsize=(10.3, 6.3), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[2.3, 1, 0.12])
    bounds = np.concatenate([lower, new, hip])
    for idx, title in enumerate(("Original 7.5 cm aerial", "Before · v21", "After · v22 review")):
        ax = fig.add_subplot(grid[0, idx])
        crop(ax, NAMED, bounds, 0.95)
        ax.set_title(title, loc="left", fontsize=11)
        if idx:
            stroke(ax, lower, ON_DARK[2])
            stroke(ax, hip, "#f5f4dc")
            stroke(ax, new if idx == 2 else old, ON_DARK[0] if idx == 2 else ON_DARK[1])
    ax = fig.add_subplot(grid[1, :])
    spans = [
        audit["v21Ends"],
        audit["v22Ends"],
        *(r["photoFrameEnds"] for r in audit["flights"].values()),
    ]
    for i, (ends, col) in enumerate(zip(spans, (ORANGE, TEAL, "#4a627f", "#745993"), strict=True)):
        ax.plot(ends, [i, i], lw=3, color=col, marker="|", ms=11, solid_capstyle="butt")
        for point, direction in zip(ends, (-1, 1), strict=True):
            ax.text(
                point + direction * 0.12,
                i,
                f"{point:.1f}",
                ha="right" if direction < 0 else "left",
                va="center",
                fontsize=8.5,
                color=col,
            )
    ax.set(
        yticks=range(4),
        yticklabels=["v21 drawing", "v22 drawing", "2020–21 flight", "2024–25 flight"],
        xlim=(-1, 14),
        ylim=(3.55, -0.55),
        xticks=range(0, 15, 2),
        xlabel="Distance northeast from the former southwest tip, in the aerial frame (m)",
    )
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Where the upper crest begins and ends", fontsize=11, loc="left")
    credit = fig.add_subplot(grid[2, :])
    credit.axis("off")
    credit.text(
        0.0,
        0.3,
        "Blue marks the lower ridge. White marks the hip.   •   Aerial and laser data © Toitū Te Whenua LINZ, CC BY 4.0",
        fontsize=8,
        color="#424f53",
        transform=credit.transAxes,
    )
    fig.suptitle(
        "2030776  ·  Two levels meet at the roof step",
        x=0.02,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.savefig(score.OUTPUT / "2030776-endpoints.png", dpi=145, facecolor="white")
    plt.close(fig)


def illustrate_pairs(pairs):
    fig, axes = plt.subplots(4, 4, figsize=(13, 13), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for i, r in enumerate(pairs):
        uid = r["building"]
        _, _, g, _, _, drawings, edits = source(uid)
        ids = r["lines"]
        pre = [metric_line(drawings[1][k], g) for k in ids]
        post = next((e for e in edits if {e["kept"], e["other"]} == set(ids)), None)
        after = (
            [(metric_line(post["after"], g), ON_DARK[0])]
            if post
            else list(zip(pre, ON_DARK[1:], strict=True))
        )
        joined = []
        if post:
            joined = [
                (metric_line(pair["before"], g), metric_line(pair["after"], g))
                for pair in post["joined"]
            ]
        elif uid == "5161375":
            valley = metric_line(drawings[1]["direct-valley-2"], g)
            joined = [(valley, valley)]
        extent = np.concatenate(
            [*pre, *(p for p, col in after), *(p for pair in joined for p in pair)]
        )
        left, right = axes[i // 2, (i % 2) * 2 : (i % 2) * 2 + 2]
        for ax in (left, right):
            crop(ax, uid, extent)
        for a, b in joined:
            stroke(left, a, "#f2ecce")
            stroke(right, b, "#f2ecce")
        for p, col in zip(pre, ON_DARK[1:], strict=True):
            stroke(left, p, col)
        for p, col in after:
            stroke(right, p, col)
        label = uid + (
            (" · wing 1" if ids[0] == "crest-ridge-1" else " · wing 2") if uid == "2027695" else ""
        )
        left.set_title(label + "  ·  before", loc="left", fontsize=10)
        right.set_title(
            r["decision"], loc="left", fontsize=10, color=TEAL if post else ORANGE, weight="bold"
        )
    ax = axes[3, 2]
    ax.legend(
        handles=legend(
            (ORANGE, BLUE, TEAL, "#ad996b"),
            ("First mark, before", "Second mark, before", "Corrected ridge", "Connected line"),
        ),
        loc="center left",
        frameon=False,
        fontsize=10,
    )
    axes[3, 3].text(
        0.0,
        0.35,
        "Aerial and laser data\n© Toitū Te Whenua LINZ\nCC BY 4.0",
        color="#425353",
        fontsize=9,
    )
    fig.suptitle(
        "Seven pairs sharing a reference crest  ·  2025 Christchurch aerial",
        fontsize=17,
        weight="bold",
        ha="left",
        x=0.012,
    )
    fig.savefig(score.OUTPUT / "seven-crest-pairs.jpg", dpi=130, facecolor="white")
    plt.close(fig)


def metric_row(label, panel):
    a, b = (panel[k]["ridge"] for k in ("before", "after"))
    return (
        f"| {label} | {a['lengthM']:.2f} → {b['lengthM']:.2f} | "
        f"{panel['beforeNearbyRidgeM']:.2f} → {panel['afterNearbyRidgeM']:.2f} | "
        f"{a['missed']} → {b['missed']} | {a['false']} → {b['false']} | "
        f"{panel['before']['sameReferencePairs']} → {panel['after']['sameReferencePairs']} |"
    )


def write_report(scores, audit, pairs, examples):
    sets = scores["sets"]
    text = [
        "# Ridge endpoints on stepped Christchurch roofs",
        "",
        "V22 draws the upper crest on 2030776 from the roof step to the hip junction. Five of the seven flagged duplicate pairs are resolved. On the fresh roofs the review drawing has fewer missed and false ridges, while continuous ridge coverage falls by 1.05 m. V21 was the automatic default for this comparison. The next study rechecks the endpoints and valley junction and tests v23 on 96 unseen roofs. [V23 results](../registered-junctions-v23/README.md)",
        "",
        "## Roof 2030776",
        "",
        "V20.1 drew two strokes through part of the same crest. The one-metre benchmark paired its 6.76 m stroke with a 6.40 m reference and awarded 6.1528 m of overlap. V21 removed that stroke. Its surviving 10.14 m line started on the lower wing, crossed a sloping face and ended before the northeast hip. The southwest and northeast ends of the photographed upper crest lay 0.72 m and 0.54 m to the side of this line. The match tolerance was 0.50 m.",
        "",
        "Both flights place the lower crest near 33.83 m and the upper crest near 35.00 m. The upper crest slopes along its length by 0.8% in 2020–21 and 0.3% in 2024–25. The surrounding surface rises across the southwest part of the old stroke and falls beyond the northeast hip. A single line through both wings cannot follow that geometry.",
        "",
        "V22 moved the southwest tip 5.56 m along the old axis and extended the northeast tip 1.55 m to the visible hip. The upper line now measures 6.15 m. The lower wing retains its own ridge.",
        "",
        "![Original aerial, both drawings and the independently located endpoints](2030776-endpoints.png)",
        "",
        "| Flight | Surveyed start → end along old axis (m) | Surveyed crest (m) | Covered by v21 → v22 (m) | SW endpoint error (m) | NE endpoint error (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for flight, e in audit["flights"].items():
        start, end = e["photoFrameEnds"]
        a, b = (e["comparisons"][k] for k in ("v21", "v22"))
        text.append(
            f"| {flight} | {start:.2f} → {end:.2f} | {e['crestLengthM']:.2f} | "
            f"{a['coveredM']:.2f} → {b['coveredM']:.2f} | "
            + " | ".join(
                f"{x:.2f} → {y:.2f}"
                for x, y in zip(a["endpointDistanceM"], b["endpointDistanceM"], strict=True)
            )
            + " |"
        )
    text.extend(
        [
            "",
            "Each flight was aligned to the aerial using other creases on the same roof. The target crest was excluded from the translation fit. Both drawings then received the same translation for a given flight. The observed lateral offsets were 0.88 m and 0.72 m. Stations are 0.22 m apart and pool returns within 0.43–0.65 m along the crest. Endpoint differences of a few tenths of a metre are within that sampling scale.",
            "",
            "The original one-metre check now credits 0.00 → 6.15 m, with 1 → 0 misses and 0 → 0 false ridges. The unaligned dense check has zero reference ridges on this building and scores 0.00 → 0.00 m, 0 → 0 misses and 1 → 2 false ridges. Its centreline window is 0.41 m, so it samples the side of the laterally offset crest. The separate aligned measurements above quantify agreement with the individual returns. All headline panel totals retain the original, unaligned check.",
            "",
            "## The seven original pairs",
            "",
            "| Building | Two v21 lines | Separation on shared part | Decision | Evidence |",
            "|---|---|---:|---|---|",
        ]
    )
    for p in pairs:
        text.append(
            f"| {p['building']} | {' / '.join(p['lines'])} | {p['distanceAcrossSharedPartM']:.2f} m | {p['decision']} | {p['reason']} |"
        )
    text.extend(
        [
            "",
            "![Before and after for every flagged pair, including both unresolved connections](seven-crest-pairs.jpg)",
            "",
            "## Comparison against the independent 2024–25 flight",
            "",
            "The fresh test included 72 stepped roofs in 53 new Christchurch imagery tiles. Selection used footprint shape before either model was scored. The new areas were separated from previous evaluation areas by at least 250 m. The earlier 80 roofs include the reported cases and are a replay. Each version used the same photo and older survey. Only the audit and the judge used the later flight.",
            "",
            "| Review ridges | One-to-one covered (m) | Continuously covered (m) | Missed references | Confirmed false ridges | Pairs sharing one crest |",
            "|---|---:|---:|---:|---:|---:|",
            metric_row("72 unseen roofs", sets["unseen"]["dense"]["review"]),
            metric_row("80 earlier roofs", sets["replay"]["dense"]["review"]),
            metric_row("Six earlier roofs with seven flags", scores["flagged"]["dense"]["review"]),
            "",
            "One-to-one length counts reference metres on matched lines. A match requires an angle within 10°, the shorter line’s ends and midpoint within 0.5 m, and at least half the length of each line in the shared corridor. Continuous coverage counts each reference metre within 0.5 m of any similarly oriented prediction, even when one endpoint misses the cutoff. Misses count unmatched reference lines. Confirmed false positives count duplicates, smooth faces and lines with a different measured type. Insufficient returns remain unresolved. These references are photographed seams classified by laser heights. They cover a subset of visible structure and have no human sign-off.",
            "",
            "The review layer changed on five unseen roofs. Close parallel pairs fell from 48 to 38, with zero new pairs. Seven pairs shared a confirmed crest before and four afterward. Hips held at 274.89 m, 41 misses and 62 false positives. Valleys held at 117.59 m and 38 misses. One formerly false valley became unresolved, so confirmed false valleys fell from 32 to 31 and unresolved extras rose from 104 to 105.",
            "",
            f"On **5162145**, moving the endpoint {max(examples['5162145']['moveM']):.2f} m brought an existing 26.42 m ridge inside the whole-line match tolerance. Continuous coverage on that roof was 26.42 m on both drawings. On **1965267**, trimming the photographed start by {max(examples['1965267']['moveM']):.2f} m accounts for essentially the entire continuous-length loss. The earlier flight first supports both facets 1.05 m along the photographed line and the later flight at 1.27 m. Both also show the crest continuing beyond the opposite photographed endpoint. Following that continuation to a supported junction is the next endpoint check.",
            "",
            "In the 80-roof replay the model introduced one false valley on 1988124 when its short branch followed a moved ridge junction. The dense checker also added the false ridge described on 2030776. These differences were retained for the v23 investigation.",
            "",
            "### All types and both drawing layers on the 72 unseen roofs",
            "",
            *table(sets["unseen"], "dense"),
            "",
            "### One-metre grid cross-check",
            "",
            "| Review ridges | One-to-one covered (m) | Continuously covered (m) | Missed references | Confirmed false ridges | Pairs sharing one crest |",
            "|---|---:|---:|---:|---:|---:|",
            metric_row("72 unseen roofs", sets["unseen"]["metreGrid"]["review"]),
            metric_row("80 earlier roofs", sets["replay"]["metreGrid"]["review"]),
            "",
            "## Reproduce the drawings",
            "",
            'Run `task property:roof-network:trace-height-ridges CLI_ARGS="2030776 --version v22"` for the candidate and use `--version v21` for the baseline. `task property:roof-network:evaluate-crest-spans` verifies the registered data and reproduces this comparison. The endpoint solver uses the existing aerial seam detector, the older flight’s individual building returns and the local roof connections. This change affects geometric selection and endpoint placement.',
            "",
            "The full tables include every building, both drawing layers, unresolved extras and the preserved prediction history. [Scores](scores.json) · [Per-roof results](per-roof.json.gz) · [Endpoint and pair measurements](survey-checks.json)",
            "",
            "Aerial photographs and laser returns © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. "
            + LINKS,
        ]
    )
    atomic_text(score.OUTPUT / "README.md", "\n".join(text) + "\n")


def generate():
    cv2.setNumThreads(1)
    scores = read(score.SCORES)
    if (
        scores["ledger"] != digest(score.LEDGER)
        or scores["release"] != digest(model.REGISTRATION)
        or scores["inputProtection"] != digest(model.__file__)
    ):
        raise ValueError("Report inputs do not match the frozen results")
    records = {r["id"]: r for r in saved(score.LEDGER)}
    named = named_audit(records[NAMED])
    pairs = review_pairs(records)
    unseen = unseen_endpoints(records)
    atomic_json(
        score.OUTPUT / "survey-checks.json",
        dict(checkpoint=scores["release"], named=named, pairs=pairs, unseenExamples=unseen),
    )
    illustrate_named(named)
    illustrate_pairs(pairs)
    write_report(scores, named, pairs, unseen)
    print(score.OUTPUT / "README.md", flush=True)


if __name__ == "__main__":
    generate()
