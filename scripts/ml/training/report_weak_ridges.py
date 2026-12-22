"""Show the three diagnostic roofs, the holdout measurements, and every newly false ridge."""

import numpy as np

from .. import roof_height_ridges as model
from ..scene_training import atomic_json, atomic_text
from . import evaluate_weak_ridges as evaluation
from . import reserve_weak_ridge_roofs as src
from . import train_fold_retrace as nz
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .report_fold_consensus import diagram

LABELS = {-1: "inconclusive", 0: "plane", 1: "ridge", 2: "hip", 3: "valley"}


def profiles(c, p):
    p = np.asarray(p, float).reshape(1, 2, 2)
    entry = {"lengthM": float(np.linalg.norm(p[0, 1] - p[0, 0]) * c.g), "points": p[0].tolist()}
    for key, surface in (("2020–21", c.history), ("2024–25", c.judge)):
        label = nz.height_labels(p, c.mask, surface.offset, c.g, surface.dsm, surface.terrain)[0]
        features = dict(
            zip(model.HEIGHT_FEATURES, model.height_features(surface, c.roof, p)[0], strict=True)
        )
        entry[key] = dict(
            classification=LABELS[label],
            validFraction=features["valid"],
            alongSlopePercent=round(100 * features["level_grade"], 2)
            if features["valid"]
            else None,
            faceDropsAt225cmM=[round(2.25 * features[n], 3) for n in ("rise_low", "rise_high")]
            if features["valid"]
            else None,
        )
    return entry


def examples(cases_to_show, rows):
    diagrams, readings = [], {}
    for c in cases_to_show:
        base = model.parent.predict(c.photo, c.roof, c.g)["reviewCrests"]
        out = model.predict(c.photo, c.roof, c.g, c.history)["reviewCrests"]
        old = {r["id"]: r for r in base["lines"]}
        new = {r["id"]: r for r in out["lines"]}
        entry = rows[c.id]["review"]
        if out["heightRidgeEdits"] != entry["edits"]:
            raise ValueError("Displayed model differs from recorded evaluation")
        refs = c.references()
        record = {f"reference-ridge-{i + 1}": profiles(c, p) for i, p in enumerate(refs["ridge"])}
        if c.id == "1941983":
            record["transverse-hip"] = profiles(c, old["crest-hip-5"]["points"])
        for e in entry["edits"]:
            for side in ("before", "after"):
                if e[side]:
                    r = e[side]
                    record[f"{side}-{r['id']}"] = profiles(c, r["points"])
        readings[c.id] = record
        main = sorted(set(old) | set(new))
        laser = [(k, p) for k in ("hip", "ridge") for p in refs[k]]
        focus = c.roof.exterior.coords
        if rows[c.id]["split"] == "test":
            main = [e["before"]["id"] for e in entry["edits"] if e["before"]]
            focus = [p for k in main for p in old[k]["points"] + new[k]["points"]]
            points = np.array(focus)
            mid = points.mean(0)
            extent = max(4 / c.g, np.max(points.max(0) - points.min(0)))
            focus = [mid - extent, mid + extent]
            laser = [("hip", refs["hip"][i]) for i in entry["hip"]["lost"]]
            label = (
                f"{c.id}   ·   Blind test. The later flight identifies the blue segment as a hip."
            )
        else:
            label = {
                "1941024": "1941024   ·   Both ridges end at the hip junctions.",
                "1941983": "1941983   ·   The short transverse seam slopes in both surveys.",
                "1941984": "1941984   ·   Recovered the 2.23 m ridge and removed the downhill extension.",
            }[c.id]

        def axes(graph, main=main):
            return [
                (graph[i]["kind"], graph[i]["points"])
                for i in main
                if i in graph and graph[i]["kind"] in ("ridge", "hip")
            ]

        diagrams.append((label, c.photo, focus, [[], axes(old), axes(new), laser]))
    diagram(
        src.REPORT / "christchurch-stepped-roofs.jpg",
        "Christchurch stepped roofs",
        "Mint shows ridges. Blue shows hips. The right column shows photographed seams the independent 2024–25 laser survey could classify.",
        [
            "Original aerial",
            "v19  ·  Aerial only",
            "v20  ·  Aerial + 2020–21 heights",
            "2024–25 height check",
        ],
        diagrams,
        "Imagery and elevation © original providers, via Toitū Te Whenua Land Information New Zealand, CC BY 4.0. Model panels show review candidates.",
    )
    atomic_json(src.REPORT / "laser-checks.json", readings)
    return readings


def pair(x, field, digits=None):
    def fmt(v):
        return str(v) if digits is None else f"{v:,.{digits}f}"

    return " → ".join(fmt(x[s][field]) for s in ("v19", "v20"))


def table(title, entries):
    lines = [
        f"## {title}",
        "",
        "| Roofs and drawing | Surveyed ridge length | Length covered | Misses | Confirmed false ridges | Unconfirmed extra ridges | Confirmed double ridges |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, x in entries:
        lines.append(
            f"| {name} | {x['v19']['markedM']:,.2f} m | {pair(x, 'coveredM', 2)} m | {pair(x, 'missed')} | {pair(x, 'wrong')} | {pair(x, 'unconfirmed')} | {pair(x, 'sameReference')} |"
        )
    return lines + [""]


def run():
    summary = read(evaluation.SCORES)
    if summary["model"] != digest(model.REGISTRATION) or summary["ledger"] != digest(
        evaluation.LEDGER
    ):
        raise ValueError("The release or per-roof evidence changed")
    groups = summary["sets"]
    rows = saved(evaluation.LEDGER)
    records = {r["id"]: r for r in rows}
    regressions = [
        r
        for r in rows
        if r["split"] == "test"
        and r["review"]["ridge"]["v20"]["wrong"] > r["review"]["ridge"]["v19"]["wrong"]
    ]
    regressed = {r["id"] for r in regressions}
    samples = list(cases.registered_cases("christchurch-confirmation"))
    samples.extend(c for c in cases.fresh_cases("test") if c.id in regressed)
    readings = examples(samples, records)
    lines = [
        "# Height checks for weak Christchurch ridges",
        "",
        "v20 reads the original aerial and the 2020–21 laser surface. The model measures the slope along each seam and the drops on both sides. It can change the type of an existing fold in place, extend it to a supported endpoint, or withdraw a projected ridge that runs downhill. A nearby competing line blocks a second stroke. Existing shared endpoints anchor the line.",
        "",
        "![The original aerial, two models and the later survey for four Christchurch roof details](christchurch-stepped-roofs.jpg)",
        "",
    ]
    lines.extend(
        table(
            "Three diagnostic roofs, including review candidates",
            [(i, records[i]["review"]["ridge"]) for i in sorted(evaluation.NAMED)],
        )
    )
    selected = readings["1941984"]["after-crest-hip-5"]
    wing = readings["1941984"]["before-wing-ridge-1"]
    pair_hip = readings["1941983"]["transverse-hip"]
    lines += [
        "On 1941024 both ridge tips already meet their hips. Extending a straight line to the eave would take it down a roof face.",
        "",
        f"On 1941983 the transverse seam slopes {pair_hip['2020–21']['alongSlopePercent']:.1f}% in the earlier survey and {pair_hip['2024–25']['alongSlopePercent']:.1f}% in the later survey. Both classify it as a hip.",
        "",
        f"On 1941984 the {selected['lengthM']:.2f} m transverse seam slopes {selected['2020–21']['alongSlopePercent']:.1f}% along its length in the earlier survey. The two faces fall {selected['2020–21']['faceDropsAt225cmM'][0]:.2f} and {selected['2020–21']['faceDropsAt225cmM'][1]:.2f} m at 2.25 m from it. Both surveys support a ridge. A separate {wing['lengthM']:.2f} m review candidate slopes {wing['2020–21']['alongSlopePercent']:.1f}% downhill and was removed.",
        "",
    ]
    lines.extend(
        table(
            "Blind comparison on the same 65 stepped roofs",
            [(t.capitalize(), groups["test"][t]["ridge"]) for t in evaluation.TIERS],
        )
    )
    test = groups["test"]
    lines += [
        f"These roofs occupy {test['neighbourhoods']} independent neighbourhood groups. The later survey classified {test['review']['ridge']['v19']['marked']} photographed ridge segments on {test['withRidgeReference']} roofs. All 65 count in the false-positive and duplicate checks. The automatic drawing gained {test['automatic']['ridge']['gained']} ridge matches and lost {test['automatic']['ridge']['lost']}. The review drawing gained {test['review']['ridge']['gained']} and lost {test['review']['ridge']['lost']}. Neither drawing introduced a newly overlapping pair or a new pair assigned to the same ridge. Four existing confirmed double ridges remain in the review layer.",
        "",
    ]
    for r in regressions:
        changes = [e for e in r["review"]["edits"] if e["method"] == "retype"]
        for e in changes:
            p = readings[r["id"]]["after-" + e["after"]["id"]]
            lines += [
                f"**Blind regression on roof {r['id']}.** The model called a {p['lengthM']:.2f} m section a ridge. Its longitudinal slope measures {p['2020–21']['alongSlopePercent']:.1f}% in the earlier flight and {p['2024–25']['alongSlopePercent']:.1f}% in the later one. The later laser classifies it as a {p['2024–25']['classification']}. That change accounts for one extra false ridge and one lost hip. This case was opened after scoring. The release and the test results were kept frozen.",
                "",
            ]
    lines += [
        "The automatic layer’s confirmed false hips fell from 9 to 6, with hip misses rising from 65 to 66. Valley geometry was identical. The next independent trial should test repeatability of short ridge-versus-hip classifications near the one-metre laser sampling limit.",
        "",
    ]
    lines.extend(
        table(
            "Threshold-selection results on a separate 40 roofs",
            [(t.capitalize(), groups["validation"][t]["ridge"]) for t in evaluation.TIERS],
        )
    )
    lines += [
        "## Method and source data",
        "",
        "The footprint-only reservation allocated 33 development, 40 validation and 65 test roofs. Each crop clears earlier imagery windows by at least 12 m. Different split groups have at least 250 m of separation between building centroids. Training used 10,547 labelled seam examples from a pool of 1,925 roofs, including the 33 development roofs. The three original diagnostic roofs were rechecked against their archived v19 scores. They are separate from the blind comparison.",
        "",
        "Both versions used the same aerial pixels and outline per roof. A classified match requires the same type, at most 10° orientation difference, a 0.5 m spatial tolerance and at least half of each line supported in a one-to-one pairing. Length coverage measures the union of aligned linework and credits each part of a reference only once. The false count covers extra ridges contradicted by the later flight. Other extras are reported as unconfirmed. The reference uses photographed seam locations and an independently flown height survey to assign types. This measures survey-supported seams and does not establish completeness for seams invisible in the aerial.",
        "",
        "LINZ supplies the registered 2025 RGB photography and the independently flown one-metre elevation models under CC BY 4.0. [Christchurch aerial photography](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [2020–21 surface used for inference](https://data.linz.govt.nz/layer/109642-canterbury-christchurch-lidar-1m-dsm-2020-2021/) · [2024–25 surface used for judging](https://data.linz.govt.nz/layer/123194-canterbury-christchurch-lidar-1m-dsm-2024-2025/)",
        "",
        "Full measurements include hips, valleys, unconfirmed predictions and edit receipts. [Scores](scores.json) · [Per-roof ledger](per-roof.json.gz) · [Laser profiles on inspected seams](laser-checks.json)",
        "",
    ]
    atomic_text(src.REPORT / "first-pass.md", "\n".join(lines))


if __name__ == "__main__":
    run()
