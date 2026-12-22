"""Compare the named endpoints, publish every held-out result and check the local release decision."""

from functools import cache

import cv2
import matplotlib
import numpy as np

from .. import roof_fold_junctions as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..scene_training import atomic_json, atomic_text
from . import audit_fold_junctions as audit_folds
from . import evaluate_fold_junctions as score
from . import junction_survey_check as check
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .report_crest_spans import FLIGHTS, physical_ends, stroke
from .report_point_folds import LINKS
from .trace_height_ridges import inputs, trace

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

BUGS = {"1965267": "detail-ridge-14", "1988124": "direct-valley-1"}
COLOURS = {"ridge": "#53f4d1", "hip": "#73b9ff", "valley": "#ffaf48"}
KINDS = ("ridge", "hip", "valley")


@cache
def drawings(uid):
    im, _, g, _, original = inputs(uid, original=True)
    a, b = (trace(uid, v)["reviewCrests"] for v in ("v22", "v23"))
    return im, original, g, a, b


def line(tier, key, g):
    item = next(r for r in tier["lines"] if r["id"] == key)
    return np.asarray(item["points"]) * g


def named_audit(uid, record):
    photo, roof, g, bounds, original = inputs(uid, original=True)
    _, _, _, a, b = drawings(uid)
    if b["junctionEdits"] != record["edits"]["review"]:
        raise ValueError("Live tracer differs from frozen evaluation")
    target = BUGS[uid]
    p, q = (line(t, target, g) for t in (a, b))
    u, length = model.geometry.unit(p)
    result = dict(
        building=uid,
        beforeLengthM=length,
        afterLengthM=model.geometry.unit(q)[1],
        endpointMoveM=np.linalg.norm(q - p, axis=1).tolist(),
        flights={},
    )
    guide = (
        np.asarray(next(e for e in a["crestSpanEdits"] if e["kept"] == target)["photoLineM"])
        if uid == "1965267"
        else q
    )
    early, late = score.sources(record["split"])
    clouds = (
        score.raw.points(uid, bounds, g, register=early),
        score.later.points(uid, bounds, g, register=late),
    )
    for flight, xyz in zip(FLIGHTS, clouds, strict=True):
        frame = model.Evidence(photo, roof, g, xyz, original)
        shift = frame.shift(guide)
        if shift is None:
            raise ValueError("No independent aerial-to-flight registration on " + uid)
        judge = check.survey.Judge(xyz, g)
        info = dict(
            imageToSurveyM=shift.tolist(),
            shiftAlongOriginalLineM=float(shift @ u),
            labels={},
        )
        for v, geom in (("v22", p), ("v23", q)):
            info["labels"][v] = dict(
                raw=int(judge.classify([geom / g])[0]),
                registered=int(judge.classify([(geom + shift) / g])[0]),
            )
        if uid == "1965267":
            span = frame.span(guide)
            if span is None:
                raise ValueError("No measured ridge span on " + uid)
            truth = model.oriented(physical_ends(span), p)
            info.update(
                crestM=float(np.ptp(span.bounds)),
                observedStops=list(span.stopped),
                coveredM=[
                    coverage([truth], [geom + shift])["human"]["matchedM"] for geom in (p, q)
                ],
                distanceToMeasuredEndM=[
                    np.linalg.norm(geom + shift - truth, axis=1).tolist() for geom in (p, q)
                ],
            )
        else:
            f = model.trough_fit(xyz, q, shift)
            if f is None:
                raise ValueError("No two rising faces at the new valley")
            info["faces"] = f.record()
        result["flights"][flight] = info
    return result


def show_roofs(records, ids, titles, filename):
    fig, axes = plt.subplots(len(ids), 3, figsize=(10.8, 3.02 * len(ids) + 0.90))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.095, top=0.935, wspace=0.055, hspace=0.27)
    for row, uid in enumerate(ids):
        im, source, g, before, after = drawings(uid)
        edits = records[uid]["edits"]["review"]
        if edits != after["junctionEdits"]:
            raise ValueError("Illustration differs from evaluated drawing")
        affected = {x["after"]["id"] for e in edits for x in e["lines"]}
        sets = [[r for r in t["lines"] if r["id"] in affected] for t in (before, after)]
        coords = np.concatenate([np.asarray(r["points"]) * g for lines in sets for r in lines])
        mid = (coords.max(0) + coords.min(0)) / 2
        h = max(3.45, 0.58 * np.ptp(coords[:, 1]) + 0.9, 0.40 * np.ptp(coords[:, 0]) + 0.8)
        for col, ax in enumerate(axes[row]):
            ax.imshow(
                source,
                extent=(-g / 2, (im.width - 0.5) * g, (im.height - 0.5) * g, -g / 2),
                interpolation="nearest",
            )
            w = 1.42 * h
            ax.set(xlim=(mid[0] - w, mid[0] + w), ylim=(mid[1] + h, mid[1] - h))
            ax.axis("off")
            if row == 0:
                ax.set_title(
                    ("Original aerial", "Before · v22 review", "After · v23 review")[col],
                    fontsize=12,
                    loc="left",
                    pad=9,
                )
            if col:
                for r in sets[col - 1]:
                    stroke(ax, np.asarray(r["points"]) * g, COLOURS[r["kind"]])
            if col == 0:
                ax.text(
                    0.025,
                    0.965,
                    uid,
                    transform=ax.transAxes,
                    va="top",
                    color="white",
                    weight="bold",
                    fontsize=9,
                    bbox=dict(facecolor="#19363a", edgecolor="none", alpha=0.88, pad=3.5),
                )
                x, y = mid[0] - w * 0.88, mid[1] + h * 0.80
                ax.plot([x, x + 2], [y, y], color="#20393b", lw=4)
                ax.plot([x, x + 2], [y, y], color="white", lw=2)
                ax.annotate(
                    "2 m",
                    (x + 1, y),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    color="white",
                    fontsize=7,
                    bbox=dict(facecolor="#213634", edgecolor="none", alpha=0.65, pad=1),
                )
        axes[row, 1].text(
            0.5,
            -0.10,
            titles[row],
            transform=axes[row, 1].transAxes,
            ha="center",
            fontsize=10,
            color="#243e42",
        )
    fig.legend(
        handles=[Line2D([0], [0], color=c, lw=4, label=k.title()) for k, c in COLOURS.items()],
        loc="lower left",
        ncol=3,
        bbox_to_anchor=(0.019, 0.003),
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.974,
        0.036,
        "Changed traces only   ·   Aerial © Toitū Te Whenua LINZ, CC BY 4.0",
        ha="right",
        fontsize=8,
        color="#42565a",
    )
    fig.savefig(
        score.OUT / filename, dpi=156, facecolor="white", bbox_inches="tight", pad_inches=0.13
    )
    plt.close(fig)


def gate(scores):
    card = read(model.REGISTRATION)["defaultGate"]
    failures = []
    for dataset in card["panels"]:
        for name in card["checks"]:
            panel = scores["sets"][dataset][name][card["tier"]]
            if panel["newVsDefault"]:
                failures.append((dataset, name, "new close ridge pair"))
            for k in KINDS:
                a, b = (panel[v][k] for v in ("default", "after"))
                if (
                    a["continuousM"] > b["continuousM"] + 0.01
                    or b["false"] > a["false"]
                    or b["missed"] > a["missed"]
                ):
                    failures.append((dataset, name, k))
    return dict(comparedWith=card["baseline"], passed=not failures, failures=failures)


def value(a, b, field):
    form = ".2f" if field.endswith("M") else "d"
    return f"{a[field]:{form}} → {b[field]:{form}}"


def panel_table(panel, version="before"):
    rows = [
        "| Line type | Reference lines | Length on whole-line matches (m) | Continuous length covered (m) | Missed lines | Confirmed false lines | Unresolved extras |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in KINDS:
        a, b = (panel[v][k] for v in (version, "after"))
        vals = [
            value(a, b, f) for f in ("lengthM", "continuousM", "missed", "false", "unsupported")
        ]
        rows.append(f"| {k.title()} | {a['reference']} | " + " | ".join(vals) + " |")
    return rows


def report(scores, audit, records, misses, human):
    sets = scores["sets"]
    unseen = sets["unseen"]
    ridge, valley = (audit["named"][i] for i in BUGS)
    if not audit["localAutomaticRelease"]["passed"]:
        raise ValueError("Local automatic promotion criteria failed")
    recovered = [
        uid
        for uid, r in records.items()
        if r["split"] == "unseen"
        and r["dense"]["review"]["after"]["valley"]["missed"]
        < r["dense"]["review"]["before"]["valley"]["missed"]
    ]

    def gained_metres(uid):
        panel = records[uid]["dense"]["review"]
        return panel["after"]["valley"]["continuousM"] - panel["before"]["valley"]["continuousM"]

    counts = misses["categories"]
    doc = [
        "# Ridge ends and valleys on stepped roofs",
        "",
        f"On {unseen['roofs']} unseen Christchurch roofs the revised review drawing recovers two valleys and 6.03 m of valley length, removes one false hip, and introduces no new close ridge pairs. Three roofs changed. The earlier drawing was v22. The automatic drawing was tested separately against its former local default, v21.",
        "",
        "## The two recovered valleys",
        "",
        f"On 1936851 the roof falls towards a crease that the model had drawn as a hip. Reclassifying it recovers {gained_metres('1936851'):.2f} m. On 5140818 it adds a valley running to the eave and recovers {gained_metres('5140818'):.2f} m. All four cross-sections on each line show rising sides in the earlier laser flight. The independent later flight matches both cases. Its one-metre elevation grid credits the same valley length before and after.",
        "",
        "![Original aerial and the changed line before and after on both unseen roofs](unseen-valleys.jpg)",
        "",
        "## Previously reported roofs",
        "",
        f"On 1965267 other creases place the aerial {ridge['flights'][FLIGHTS[0]]['shiftAlongOriginalLineM']:.2f} m and {ridge['flights'][FLIGHTS[1]]['shiftAlongOriginalLineM']:.2f} m along the ridge from the two survey coordinates. The older tracer corrected sufficiently large sideways offsets and cut the eastern tip short. V23 restores that tip by {ridge['endpointMoveM'][0]:.2f} m and joins the opposite end to two photographed hips at one vertex. The ridge grows from {ridge['beforeLengthM']:.2f} to {ridge['afterLengthM']:.2f} m. On this roof the fixed-coordinate reference credits 0.91 m more ridge and 0.63 m less hip. Hip misses and false hips hold steady.",
        "",
        "| Flight on 1965267 | Measured crest (m) | Covered crest, v22 → v23 (m) | Distance to eastern stop (m) | Distance to western stop (m) |",
        "|---|---:|---:|---:|---:|",
    ]
    if set(recovered) != {"1936851", "5140818"}:
        raise ValueError("Unexpected held-out examples")
    for label, d in ridge["flights"].items():
        a, b = d["coveredM"]
        e, f = d["distanceToMeasuredEndM"]
        doc.append(
            f"| {label} | {d['crestM']:.2f} | {a:.2f} → {b:.2f} | {e[0]:.2f} → {f[0]:.2f} | {e[1]:.2f} → {f[1]:.2f} |"
        )
    doc += [
        "",
        f"On 1988124 the short valley followed a ridge tip across the sloping face after an earlier merge. Its junction moves {valley['endpointMoveM'][0]:.2f} m to the intersection of two photographed seams. Each flight measures a longitudinal grade of about 28% and rising faces on both sides. With a common aerial-to-flight alignment, the check credits 0.00 → 3.71 m and 2 → 1 valley misses on this roof. The fixed-coordinate check credits 0.00 → 0.00 m and 3 → 3 valley misses. Its ridge check improves from 1 → 0 misses and 1 → 0 false ridges.",
        "",
        "![Original aerial and the ridge and valley junctions before and after](roof-comparison.jpg)",
        "",
        "The previously checked hip on 2110512 and upper crest on 2030776 retain their geometry. On 1955783 the extended review ridge gains 0.74 m of continuous coverage against the later flight. Its one close pair still needs review. The pairs on 1988122 and 5161375 also await a person’s endpoint marks.",
        "",
        "## Ninety-six unseen roofs",
        "",
        "Footprint shape determined eligibility. The sample covers 58 imagery tiles separated by at least 250 m from previously tested image windows and from one another. The model, its inputs, the roster and the score definitions were frozen before evaluation. Every drawing used the 2025 aerial and the 2020–21 returns. Scoring used separate 2024–25 returns. The 152 older roofs below were available for development.",
        "",
        "### Review drawing against the later flight",
        "",
        *panel_table(unseen["dense"]["review"]),
        "",
        "The earlier drawing had 32 close ridge pairs and the new drawing has 32. One pair still matches the same measured crest. The one-to-one ridge total increases even where existing strokes already cover the same reference metres.",
        "",
        f"The {misses['count']} remaining valley misses break down into {counts['noTraceCovering20Percent']} where no line type covers 20% of the reference, {counts['partialValley']} with a drawn valley covering at least 20% that fails the whole-line match, and {counts['wholeLineOtherType']} with a whole-line match labelled as a hip or ridge. These counts identify work for a separate development sample. [All remaining misses](remaining-valleys.json)",
        "",
        "### Both drawings after the same aerial-to-flight alignment",
        "",
        f"Other roof geometry supports a building-wide correction on {unseen['registeredRoofs']} roofs. The other roofs retain the original coordinates. This check derives its own reference set. Compare versions within each table.",
        "",
        *panel_table(unseen["registered"]["review"]),
        "",
        "### Automatic drawing against the former v21 default",
        "",
        *panel_table(unseen["dense"]["automatic"], "default"),
        "",
        "The automatic drawing gains 0.66 m of continuous ridge coverage on the new roofs. Its miss and false-positive counts hold steady for all three types. V23 passed the prespecified automatic release checks on all three panels using both the original and aligned coordinates. The local Christchurch tracer uses it by default when the native aerial and registered individual laser returns are available. Wider review proposals include both recovered valleys. They need an explicit human decision before use as training labels.",
        "",
        "The wider v21 review drawing missed 48 ridges and had 67 false ridges on these roofs. Both v22 and v23 missed 49, with 66 false ridges. The automatic release decision uses the stricter automatic drawing.",
        "",
        "## The 152 earlier roofs",
        "",
    ]
    for split in ("replay72", "replay80"):
        doc += [
            f"### {sets[split]['roofs']} earlier roofs, fixed-coordinate review",
            "",
            *panel_table(sets[split]["dense"]["review"]),
            "",
        ]
    doc += [
        "## Mooroolbark human edits",
        "",
        f"The {human['roofs']} signed roofs have their original photos and {human['complete']} complete human drawing. These inputs lack the registered individual laser returns used by the Christchurch correction. Replaying the photo-only path reproduced the same ridge, hip and valley geometries for both versions.",
        "",
        "| Review line | Human marks | Continuous length covered (m) | Misses | Confirmed false lines |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {k.title()} | {v['after']['marked']} | "
            + " | ".join(value(v["before"], v["after"], f) for f in ("coveredM", "missed", "wrong"))
            + " |"
            for k, v in human["review"].items()
        ],
        "",
        "Five human drawings cover only part of the roof. Extra lines without a signed decision remain unresolved. [Each signed roof and both drawing layers](mooroolbark-human-edits.json)",
        "",
        "## Reading the numbers",
        "",
        "Continuous coverage counts each measured reference metre once within 0.5 m of a similarly oriented trace. Whole-line matching requires the shorter line’s ends and midpoint within 0.5 m, directions within 10°, and at least half of each line in the shared corridor. Misses are unmatched references. Confirmed false positives include duplicates, smooth faces and independently verified wrong types. The unresolved column counts extra traces with insufficient laser evidence. References are a subset of photographed creases verified by height. There are no human-drawn reference labels in this Christchurch panel.",
        "",
        "The gain comes from geometric inference over the original image and registered point heights. The network weights are the same. New valley candidates require a photographed seam, measurable rises on both sides, and an outlet at an eave or a continuing valley. The ridge and valley arms of a supported junction move together. The local drawing preserves signed marks and pending duplicate decisions.",
        "",
        "Reproduce the full evaluation with `task property:roof-network:evaluate-fold-junctions`. Trace one registered roof with `task property:roof-network:trace-height-ridges CLI_ARGS=5140818`. Adding `--version v22` or `--version v21` to the arguments replays those versions.",
        "",
        "[All scores](scores.json) · [Per-roof outcomes and changed lines](per-roof.json.gz) · [Two-flight measurements and release decision](incident-checks.json) · [Previous endpoint study](../crest-endpoints-v22/README.md)",
        "",
        "Aerial photographs and laser data © Toitū Te Whenua Land Information New Zealand, CC BY 4.0. "
        + LINKS,
    ]
    atomic_text(score.OUT / "README.md", "\n".join(doc) + "\n")


def generate():
    cv2.setNumThreads(1)
    scores = read(score.SCORES)
    if scores["release"] != digest(model.REGISTRATION) or scores["ledger"] != digest(score.LEDGER):
        raise ValueError("Release and evaluation disagree")
    records = {r["id"]: r for r in saved(score.LEDGER)}
    audit = dict(
        release=scores["release"],
        named={uid: named_audit(uid, records[uid]) for uid in BUGS},
        localAutomaticRelease=gate(scores),
    )
    for uid in ("1936851", "5140818", "2030776", "1965267", "1988124"):
        if trace(uid)["reviewCrests"]["junctionEdits"] != records[uid]["edits"]["review"]:
            raise ValueError("Default local trace differs from frozen comparison")
    atomic_json(score.OUT / "incident-checks.json", audit)
    show_roofs(
        records,
        tuple(BUGS),
        (
            "Restored ridge endpoint and shared hip junction",
            "Valley meets the ridge on the photographed seam",
        ),
        "roof-comparison.jpg",
    )
    show_roofs(
        records,
        ("1936851", "5140818"),
        (
            "A crease labelled as a hip follows a surveyed trough",
            "A missed valley drains to the eave",
        ),
        "unseen-valleys.jpg",
    )
    misses = audit_folds.audit_misses(records)
    human = audit_folds.local_human()
    atomic_json(score.OUT / "remaining-valleys.json", misses)
    atomic_json(score.OUT / "mooroolbark-human-edits.json", human)
    report(scores, audit, records, misses, human)
    print(score.OUT / "README.md")


if __name__ == "__main__":
    generate()
