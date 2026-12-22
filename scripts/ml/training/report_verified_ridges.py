"""Show the diagnosed roofs and inspect both the gains and the errors in the untouched confirmation."""

from itertools import combinations

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from .. import roof_line_continuity as continuity
from .. import roof_verified_ridges as model
from ..scene_training import atomic_json, atomic_text
from . import audit_verified_ridge_lengths as lengths
from . import confirm_verified_ridges as evaluation
from . import report_weak_ridges as initial
from . import weak_ridge_cases as cases
from .evaluate_roof_crests import read
from .measure_line_continuity import ref_identity
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved
from .report_fold_consensus import diagram
from .trace_height_ridges import inputs

REPORT = evaluation.REPORT
NEW = "v20.1"
TITLES = [
    "Original aerial",
    "v19  ·  Aerial only",
    "v20.1  ·  Earlier laser + aerial",
    "Later laser check",
]
CAPTION = "Mint shows ridges. Blue shows hips. The right column shows the photographed folds classified by the independent 2024–25 flight."
CREDIT = "Aerial and elevation imagery via Toitū Te Whenua Land Information New Zealand, CC BY 4.0. Model panels include review candidates."


def draw_row(row, label, inspect=None):
    uid = row["id"]
    im, roof, g, bounds = inputs(uid)
    c = cases.case(uid, row["split"], im, roof, g, bounds)
    base = model.v20.parent.predict(im, roof, g)["reviewCrests"]
    after = model.predict(im, roof, g, c.history)["reviewCrests"]
    data = row["review"]
    if after["heightRidgeEdits"] != data["edits"] or after["retainedHips"] != data["retainedHips"]:
        raise ValueError("Illustrated changes differ from the evaluated model")
    old = {r["id"]: r for r in base["lines"]}
    new = {r["id"]: r for r in after["lines"]}
    refs = c.references()
    ids = set(old) | set(new)
    focus = roof.exterior.coords
    checked = [(k, p) for k in ("hip", "ridge") for p in refs[k]]
    audit = {}
    if inspect == "gain":
        existing = []
        for a, b in combinations(
            (r for r in old.values() if r["kind"] == "ridge" and new.get(r["id"]) == r), 2
        ):
            p, q = (np.asarray(r["points"]) * g for r in (a, b))
            band = continuity.overlap(p, q, 1)
            if band is None:
                continue
            left, right, normal = band
            existing.append(
                dict(
                    lines=[a["id"], b["id"]],
                    lengthsM=[
                        round(float(np.linalg.norm(line[1] - line[0])), 1) for line in (p, q)
                    ],
                    gapM=round(float(abs((left - right) @ normal).mean()), 2),
                )
            )
        if existing:
            audit["longestExistingClosePair"] = max(existing, key=lambda p: min(p["lengthsM"]))
    if inspect == "error":
        ids = {e["after"]["id"] for e in data["edits"] if e["method"] == "retype"}
        checked = [("hip", refs["hip"][i]) for i in data["hip"]["lost"]]
        audit["profiles"] = {k: initial.profiles(c, new[k]["points"]) for k in ids}
    if inspect == "close":
        pairs = data["newWidePairs"]
        ids = {v for a, b, _ in pairs for v in (a, b)}
        indices = set()
        pairs_found = []
        for a, b, kind in pairs:
            p = np.asarray(new[a]["points"]) * g
            q = np.asarray(new[b]["points"]) * g
            left, right, normal = continuity.overlap(p, q, 1)
            gt = np.array(refs["ridge"]) * g
            ix = [
                ref_identity(left, continuity.unit(p)[0], gt),
                ref_identity(right, continuity.unit(q)[0], gt),
            ]
            membership = "ambiguous" if None in ix else "same" if ix[0] == ix[1] else "distinct"
            if kind != membership:
                raise ValueError("The displayed reference assignment differs from the scored pair")
            indices.update(index for index in ix if index is not None)
            pairs_found.append(
                dict(
                    lines=[a, b],
                    referenceIndices=ix,
                    referenceAssignment=membership,
                    gapM=round(float(abs((left - right) @ normal).mean()), 3),
                )
            )
        checked = [("ridge", refs["ridge"][i]) for i in sorted(indices)]
        audit["closePairs"] = pairs_found
    if inspect in ("error", "close", "gain"):
        focus_ids = (
            {e["after"]["id"] for e in data["edits"] if e["after"]} if inspect == "gain" else ids
        )
        pts = np.concatenate(
            [
                np.asarray(graph[k]["points"])
                for k in focus_ids
                for graph in (old, new)
                if k in graph
            ]
        )
        mid = (pts.min(0) + pts.max(0)) / 2
        half = max(3.7 / g, float(np.ptp(pts, axis=0).max()) * 0.75)
        focus = [mid - half, mid + half]

    def axes(graph):
        return [
            (graph[k]["kind"], graph[k]["points"])
            for k in sorted(ids)
            if k in graph and graph[k]["kind"] in ("hip", "ridge")
        ]

    overlays = [[], axes(old), axes(new), checked]
    if inspect:
        reservation = evaluation.reservation
        r = next(r for r in saved(reservation.SHAPES) if r["id"] == uid)
        path = reservation.registered_path(
            r["tile"], read(reservation.MANIFEST)["imagery"][r["tile"]]
        )
        with rasterio.open(path) as ds:
            native = Image.fromarray(
                np.moveaxis(ds.read((1, 2, 3), window=Window(*r["window"])), 0, 2)
            )
        scale = native.width / im.width
        focus = (np.asarray(focus) + 0.5) * scale - 0.5
        overlays = [
            [(kind, (np.asarray(p) + 0.5) * scale - 0.5) for kind, p in col] for col in overlays
        ]
        im = native
    return (label, im, focus, overlays), audit


def metric_rows(title, entries):
    lines = [
        f"## {title}",
        "",
        "| Roofs and drawing | Length on one-to-one ridge matches | All aligned reference length | Missed ridges | Confirmed false ridges | Unconfirmed extras | Confirmed double ridges |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, x, matched in entries:
        before = x["v19"]
        after = x[NEW]

        def pair(field, fmt="d", before=before, after=after):
            return f"{before[field]:{fmt}} → {after[field]:{fmt}}"

        lines.append(
            f"| {name} | {matched['v19']:,.2f} → {matched[NEW]:,.2f} m | {pair('coveredM', ',.2f')} m | {pair('missed')} | {pair('wrong')} | {pair('unconfirmed')} | {pair('sameReference')} |"
        )
    return lines + [""]


def run():
    summary = read(evaluation.SCORES)
    if (
        digest(model.REGISTRATION) != summary["model"]
        or digest(evaluation.LEDGER) != summary["ledger"]
    ):
        raise ValueError("Confirmation report does not match the frozen model")
    rows = saved(evaluation.LEDGER)
    single = read(lengths.AUDIT)
    if single["ledger"] != summary["ledger"] or single["release"] != summary["model"]:
        raise ValueError("Length audit and model results differ")
    records = {r["id"]: r for r in rows}
    original = [
        ("1941024", "1941024   ·   Both ridge tips already meet the hips."),
        ("1941983", "1941983   ·   Both flights show the short transverse seam sloping."),
        ("1941984", "1941984   ·   A 2.23 m crest recovered. A downhill extension removed."),
    ]
    examples = [draw_row(records[uid], label)[0] for uid, label in original]
    diagram(
        REPORT / "three-stepped-roofs.jpg",
        "Three Christchurch roofs with stepped eaves",
        CAPTION,
        TITLES,
        examples,
        CREDIT,
    )
    blind = [r for r in rows if r["split"] == "independent"]

    def gain(r):
        u = single["perRoof"][r["id"]]["review"]
        return u[NEW] - u["v19"]

    best = max(blind, key=gain)
    samples = [
        (
            best,
            f"{best['id']}   ·   Largest gain on one-to-one ridge matches, {gain(best):.2f} m.",
            "gain",
        )
    ]
    bad = [
        r
        for r in blind
        if r["review"]["ridge"][NEW]["wrong"] > r["review"]["ridge"]["v19"]["wrong"]
    ]
    nearby = [r for r in blind if r["review"]["newWidePairs"]]
    samples.extend(
        (
            r,
            f"{r['id']}   ·   Two nearby review candidates. A second physical ridge needs confirmation.",
            "close",
        )
        for r in nearby
    )
    samples.extend(
        (
            r,
            f"{r['id']}   ·   Error. The later survey identifies the changed section as a hip.",
            "error",
        )
        for r in bad
    )
    visuals = []
    audit = {}
    for r, label, inspect in samples:
        panel, receipt = draw_row(r, label, inspect)
        visuals.append(panel)
        audit[r["id"]] = receipt
    diagram(
        REPORT / "independent-stepped-roofs.jpg",
        "What changed on the new test roofs",
        CAPTION,
        TITLES,
        visuals,
        CREDIT,
    )
    for r in nearby:
        audit[r["id"]]["review"] = (
            "Check the short parallel candidate on the native aerial and with finer heights. The intervening low point is unresolved."
        )
        audit[r["id"]]["interveningTroughM"] = single["interveningTroughM"][r["id"]]
    for r in bad:
        audit[r["id"]]["review"] = (
            "Check ridge versus hip. The two survey flights disagree on the slope of this section."
        )
    atomic_json(REPORT / "inspected-confirmation.json", audit)
    groups = summary["sets"]
    ind = groups["independent"]
    auto = ind["automatic"]
    review = ind["review"]
    relevant = [
        ("Automatic", auto["ridge"], single["sets"]["independent"]["automatic"]),
        ("Including review candidates", review["ridge"], single["sets"]["independent"]["review"]),
    ]
    lines = [
        "# Laser-checked ridges on stepped Christchurch roofs",
        "",
        "The individual returns from both flights resolve the two reported cases. The 3.18 m seam on 2110512 is level. On 1955783 the two marks cross one physical crest. [Point-level follow-up and new held-out results](../point-verified-folds-v21/README.md)",
        "",
        f"On {ind['roofs']} newly reserved roofs across {summary['neighbourhoods']} areas, the final model recovered {auto['ridge']['gained']} ridges automatically and {review['ridge']['gained']} with review candidates included. The independent survey found one additional false ridge. Both layers retained every previously matched ridge and added zero confirmed double ridges.",
        "",
    ]
    lines += metric_rows("New geography, held out until v20.1 was frozen", relevant)
    lines += [
        f"The later flight classified {auto['ridge']['v19']['marked']} photographed ridge segments spanning {auto['ridge']['v19']['markedM']:.2f} m on {ind['withRidgeReference']} of the {ind['roofs']} roofs. All {ind['roofs']} roofs count in checks for false and duplicate ridges. The stricter length measure credits each predicted line to a single matched reference. The all-aligned measure also includes partial matches and can credit both photographed edges of a single roof cap. On 1937994 a single stroke earns 10.01 m on one-to-one matches and 29.49 m on all aligned reference segments.",
        "",
        "![Original aerial, v19, v20.1 and the later survey on independent examples](independent-stepped-roofs.jpg)",
        "",
    ]
    for r in bad:
        for p in audit[r["id"]]["profiles"].values():
            lines += [
                f"**{r['id']} needs a human check.** The {p['lengthM']:.2f} m section slopes {p['2020–21']['alongSlopePercent']:.1f}% in the earlier survey and {p['2024–25']['alongSlopePercent']:.1f}% in the later one. The later flight classifies it as a {p['2024–25']['classification']}. That switch cost one hip match and added one false ridge.",
                "",
            ]
    for r in nearby:
        p = audit[r["id"]]["closePairs"][0]
        lines += [
            f"**{r['id']} needs a check for a possible double line.** The only new near-parallel review pair averages {p['gapM']:.2f} m apart. The matcher assigns two separate reference segments. The native photograph shows repeated roof courses, and neither one-metre laser surface resolves a trough between the candidates at any of five cross-sections. The second line remains review-only. The automatic layer gained zero close pairs.",
            "",
        ]
    legacy = audit[best["id"]].get("longestExistingClosePair")
    if legacy:
        lines += [
            f"In the first image, roof {best['id']} already had two long review strokes measuring {legacy['lengthsM'][0]:.1f} and {legacy['lengthsM'][1]:.1f} m, {legacy['gapM']:.2f} m apart. They are present in both versions. The length gain comes from new transverse crests. The older parallel pair also warrants review.",
            "",
        ]
    lines += metric_rows(
        "The original three diagnostic roofs",
        [
            (uid, records[uid]["review"]["ridge"], single["perRoof"][uid]["review"])
            for uid, _ in original
        ],
    )
    lines += [
        "![Original aerial and each drawing on the three stepped roofs](three-stepped-roofs.jpg)",
        "",
        "1941024 already stopped at both hip junctions. On 1941983 the short transverse seam slopes 29.5% in the earlier flight and 19.4% in the later flight. On 1941984 the corresponding 2.23 m segment has a 2.5% longitudinal slope in the earlier flight. The adjoining faces fall 0.73 m and 1.21 m at 2.25 m on either side. The model corrected the existing hip in place and removed a separate 3.32 m extension that ran downhill.",
        "",
    ]
    lines += metric_rows(
        "Replay on the first 65 roofs",
        [
            (
                t.capitalize(),
                groups["first-test-replay"][t]["ridge"],
                single["sets"]["first-test-replay"][t],
            )
            for t in evaluation.first.TIERS
        ],
    )
    lines += [
        "The first height-assisted model recovered six ridges on those 65 roofs and misclassified the 2.04 m hip on 2019626. The final model samples the older surface a second time before changing a hip into a ridge. It kept that hip and all six gains on replay. Only the subsequent 64-roof panel is a blind test of this change. [First-pass results and inspection](first-pass.md)",
        "",
        "## What the measurements cover",
        "",
        "The detector uses the original 2025 aerial, its registered footprint and a one-metre laser surface from 2020–21. Training used 10,547 classified seam examples from a pool of 1,925 roofs. Another 40 roofs were used for calibration. The most recent 64 were selected by footprint alone, on new source tiles at least 250 m from previously used areas. Each panel uses identical inputs and scoring rules for v19 and v20.1.",
        "",
        "The reference uses aerial seam locations and an independently flown 2024–25 laser survey to classify each line. A one-to-one match requires the correct type, at most 10° orientation error, a 0.5 m spatial tolerance and half of each line supported. Length counts the union of matching sections once. False positives are extra ridges contradicted by the later heights. Unresolved extras remain separately counted. Full human roof drawings would also be needed to measure folds invisible in the aerial.",
        "",
        "The experimental model is available for registered roofs. Use `task property:roof-network:trace-height-ridges CLI_ARGS=\"1941984 --version v20.1\"` for one original-image prediction. The output includes the automatic drawing, wider review candidates and the exact lines changed. `task property:roof-network:evaluate-height-ridges` reproduces the comparison.",
        "",
        "Source data are credited to Toitū Te Whenua Land Information New Zealand and the survey providers under CC BY 4.0. [2025 aerial](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [2020–21 inference surface](https://data.linz.govt.nz/layer/109642-canterbury-christchurch-lidar-1m-dsm-2020-2021/) · [2024–25 verification surface](https://data.linz.govt.nz/layer/123194-canterbury-christchurch-lidar-1m-dsm-2024-2025/)",
        "",
        "The full measurements include misses and false detections by roof and by fold type. [Scores](independent-confirmation.json) · [Length and double-line audit](one-to-one-length.json) · [Per-roof geometry changes](verified-per-roof.json.gz) · [Cases needing review](inspected-confirmation.json) · [Original three roofs’ laser profiles](laser-checks.json)",
        "",
    ]
    atomic_text(REPORT / "README.md", "\n".join(lines))


if __name__ == "__main__":
    run()
