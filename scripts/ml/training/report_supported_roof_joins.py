"""Publish the geometry trial, with losses, independent confirmation and local review links."""

import json
from collections import Counter

from ..scene_training import atomic_json
from . import evaluate_supported_roof_joins as run
from . import report_roof_plane_network as photos

OLD, PLANE, JOIN = run.earlier.BEFORE, run.earlier.AFTER, run.AFTER
OUT = run.OUT


def reference(area, t):
    with run.inputs(area) as panel:
        yield from run.earlier.references(panel, t)


def count(a, b, k):
    return f"{a[k]:,} → {b[k]:,}"


def table(report, panels, kind):
    out = [
        "| Roofs and inputs | Full lines | Length covered | Misses | Confirmed false lines |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, area, v in panels:
        b, c = (report[area][k][kind] for k in v)
        out.append(
            f"| {name} | {count(b, c, 'full')} | {b['coveredM']:,.1f} → {c['coveredM']:,.1f} m | {count(b, c, 'missed')} | {count(b, c, 'contradicted')} |"
        )
    return out


def main():
    run.earlier.old.run.train.dev.init()
    report = json.loads((OUT / "comparison.json").read_bytes())
    scores = run.saved(OUT / "scores.json.gz")
    drawings = {r["id"]: r for r in run.saved(OUT / "drawings.json.gz")}
    checks = photos.duplicate_checks(drawings, after=JOIN, destination=OUT)
    photos.illustrations(
        scores,
        drawings,
        after=JOIN,
        destination=OUT,
        fresh_panel=run.EXTRA,
        references=reference,
        mode="roofjoins",
    )
    previous = json.loads((run.roster.OUT / "comparison.json").read_bytes())
    for a in run.roster.PANELS:
        for v in run.earlier.subset_versions(a):
            if previous[a][v] != report[a][v]:
                raise ValueError("A reference or an archived score changed")
    layouts = {}
    for a in (*run.roster.PANELS, run.EXTRA):
        group = [r for r in drawings.values() if r["panel"] == a]
        layouts[a] = {
            v: dict(Counter(r[v + " layout"] for r in group))
            for v in run.versions(a)
            if v in (JOIN, run.RGB)
        }
    atomic_json(OUT / "selected-layouts.json", layouts)
    panels = [
        ("Mooroolbark · 6 human edits", "human", (OLD, JOIN)),
        ("96 new roofs · aerial only", run.EXTRA, (run.earlier.RGB[0], run.RGB)),
        ("96 new roofs · aerial and heights", run.EXTRA, (OLD, JOIN)),
        ("347 earlier blind roofs · aerial only", run.roster.FRESH, (run.earlier.RGB[0], run.RGB)),
        ("347 earlier blind roofs · aerial and heights", run.roster.FRESH, (OLD, JOIN)),
        ("472 diagnostic roofs · aerial and heights", "confirmation", (OLD, JOIN)),
        ("521 earlier test roofs · aerial and heights", "fresh", (OLD, JOIN)),
        ("178 earlier test roofs · aerial and heights", run.roster.prior.AREA, (OLD, JOIN)),
    ]
    lines = [
        "# Connected roof faces",
        "",
        "The first trial, v38, fits a continuous surface to each footprint. Its ridges, hips and valleys occur where fitted planes meet. The follow-up, v38.1, can also use seams independently located by the earlier image model. Those seams must divide actual regions of the same footprint to appear in the drawing.",
        "",
        "![Original image, previous model, whole-roof model and reference](before-after.jpg)",
        "",
        "The named local examples are fixed. The two Swiss examples illustrate a gain and a regression where those cases exist. The tables include every reserved building.",
        "",
        "## Valleys",
        "",
        *table(report, panels, "valley"),
        "",
        "## Ridges",
        "",
        *table(report, panels, "ridge"),
        "",
        "## Hips",
        "",
        *table(report, panels, "hip"),
        "",
        "## Roof faces and apexes",
        "",
        "| Roofs and inputs | Correct faces / reference | Apexes matched / reference | Extra apexes | Folds lacking two recorded supporting faces |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, area, v in panels:
        b, c = (report[area][k] for k in v)
        f0, f1 = b["faces"], c["faces"]
        peak0, peak1 = b["apex"], c["apex"]
        lines.append(
            f"| {name} | {count(f0, f1, 'matched')} / {f1['marked']:,} | {count(peak0, peak1, 'matched')} / {peak1['marked']:,} | {count(peak0, peak1, 'contradicted')} | {count(b['structure'], c['structure'], 'withoutTwoFaces')} |"
        )
    links = json.loads((OUT / "examples.json").read_bytes())["local"]
    rows = {r["id"]: r for r in scores if r["panel"] == "human"}
    lines += [
        "",
        "## Mooroolbark human edits",
        "",
        "| Roof | Matched valleys / marks | Full valleys | Length covered | Confirmed false | Unconfirmed extras | Correct faces / reference |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in links:
        b, c = (rows[r["id"]][k] for k in (OLD, JOIN))
        a, d = b["valley"], c["valley"]
        lines.append(
            f"| [{r['address']}]({r['viewer']}) | {count(a, d, 'matched')} / {d['marked']} | {len(a['whole'])} → {len(d['whole'])} | {a['coveredM']:.1f} → {d['coveredM']:.1f} m | {count(a, d, 'contradicted')} | {count(a, d, 'unconfirmed')} | {count(b['faces'], c['faces'], 'matched')} / {c['faces']['marked']} |"
        )
    t = json.loads((OUT / "training.json").read_bytes())
    s0 = sum(r[OLD] for r in checks)
    s1 = sum(r[JOIN] for r in checks)
    lines += [
        "",
        "## Duplicates and missing branches",
        "",
        f"On the 11 previously flagged footprints of parallel strokes, {s0} still met the duplicate test in v37.1 and {s1} did in v38.1. This test requires an unmatched stroke at the flagged location and a distinct parallel companion. A nearby matched valley was present at {sum(q[OLD + ' nearby matched'] for q in checks)} flagged locations before and {sum(q[JOIN + ' nearby matched'] for q in checks)} afterwards.",
        "",
        "| Previously diagnosed valleys | Matched by both | Newly recovered | Lost | Still missed |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, name in (
        ("absent", "86 originally had no candidate"),
        ("skipped", "43 originally skipped"),
    ):
        d = report["diagnosed"][k]
        lines.append(f"| {name} | {d['both']} | {d['gained']} | {d['lost']} | {d['neither']} |")
    lines += [
        "",
        "## Measurement and limits",
        "",
        f"v38.1 trained on {len(t['trainIds']):,} buildings and {t['trainingLayouts']:,} complete layouts. A separate set of {len(t['validationIds']):,} buildings selected the weights. Human edits supplied evaluation labels only. The 347-building sheet was opened after v38 froze and became a diagnostic set for v38.1. A further 96 buildings on three disjoint tiles of that sheet supplied the new confirmation. Their images and outlines were reserved before v38.1 training. All drawings were frozen before scoring those 96 buildings.",
        "",
        "Each comparison gives both models the same input. The Swiss height-assisted comparison uses a 2023 registered elevation raster alongside the original 2021 aerial. An independently constructed stereo survey supplies the reference. These six Mooroolbark roofs have aerial imagery only.",
        "",
        "A full line covers at least 90% of its matched reference within 0.5 m, in both directions. Length covered includes partial matches. Face agreement uses one-to-one overlap of at least 50%. The attachment audit checks that at least 99% of the fold runs within 2.5 cm of both named face boundaries. A closed subdivision can still put the join in the wrong place. Incomplete human edits leave some extra predictions unconfirmed.",
        "",
        "The whole-roof drawing is an optional scene view. Unclassified face boundaries can be inspected separately in the viewer. Low returns, abrupt height steps and small wings remain important error cases.",
        "",
        "The original photographs and survey geometry are © swisstopo. [New aerial and survey sources](source.json) · [Independent heights](heights.json) · [Training and selection](training.json) · [Frozen drawings](drawing-seal.json) · [Per-roof scores](per-roof.csv) · [All metrics](comparison.json) · [Flagged parallel pairs](parallel-recheck.json) · [Selected layouts](selected-layouts.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(
        "Verified all previous scores. Parallel locations",
        s0,
        "to",
        s1,
        "of",
        len(checks),
        flush=True,
    )


if __name__ == "__main__":
    main()
