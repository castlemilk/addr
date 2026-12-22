"""Publish a visual and measured endpoint, duplicate and fold comparison for the locked checkpoint."""

import numpy as np
from PIL import Image, ImageDraw

from .. import roof_line_continuity as model
from ..valley_trace_examples import font
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .train_line_continuity import REPORT
from .wing_ridge_example import GAP, MARGIN, H, W, panel


def render():
    folder = REPORT.parent
    case = read(folder / "cambridge-hips/detector-input.json")
    archive = read(folder / "cambridge-network/historical-marks.json")
    result = read(REPORT / "cambridge.json")
    source = folder / "cambridge-hips/original.png"
    if {result["photo"], case["sourceSha256"], archive["sourceSha256"]} != {digest(source)}:
        raise ValueError("Aerial source differs from the comparison")
    with Image.open(source) as f:
        im = f.convert("RGB")
    refs = [r for r in archive["lines"] if r["kind"] == "ridge"]
    region = np.array(case["eave"]["ring"])
    detail = np.array([p for r in refs if r["id"] in ("H09", "H17") for p in r["points"]])
    corners = np.array([detail.min(0) - [8, 10], detail.max(0) + [8, 10]])
    canvas = Image.new("RGB", (2 * W + 2 * MARGIN + GAP, 2 * H + 203), "#14211f")
    d = ImageDraw.Draw(canvas)

    def label(x, y, s, size=17, lead=False):
        d.text((x, y), s, font=font(size, lead), fill="#f1f7f3" if lead else "#c5d5ce")

    label(MARGIN, 13, "27 Cambridge Road", 28, True)
    label(MARGIN, 52, "Review suggestions on the same aerial", 18)
    d.line((MARGIN, 99, MARGIN + 31, 99), fill="#66f1cd", width=4)
    label(MARGIN + 42, 88, "Predicted ridge")
    for x in range(223, 256, 9):
        d.line((x, 99, x + 5, 99), fill="#fff", width=2)
    label(266, 88, "Archived ridge")
    for i, (version, state) in enumerate((("V11", "before"), ("V12", "after"))):
        x = MARGIN + i * (W + GAP)
        s = result["metrics"]["review"]["ridge"][state]
        label(
            x,
            118,
            f"{version}   {s['coveredM']:.1f} of {s['markedM']:.1f} marked metres covered",
            17,
            True,
        )
        lines = result[state]["reviewCrests"]["lines"]
        canvas.paste(panel(im, region, refs, lines), (x, 149))
        label(x, H + 160, "Central ridge and right-wing junction", 17, True)
        canvas.paste(
            panel(im, corners, [r for r in refs if r["id"] in ("H09", "H17")], lines), (x, H + 189)
        )
    canvas.save(REPORT / "cambridge-comparison.jpg", quality=93, subsampling=0)


def summary():
    local, old, new = (read(REPORT / (s + ".json")) for s in ("local", "regression", "additional"))
    cam = read(REPORT / "cambridge.json")
    blind = read(REPORT / "fieldwork-blind.json")
    card = read(model.REGISTRATION)
    learned = card["training"]
    examples = card["pairTraining"]
    stability = read(REPORT / "crop-stability.json")
    paired_train = read(REPORT / "crop-training.json")
    saved = cam["savedScene"]
    live = saved["currentOutline"]["review"]["ridge"]
    fixed = saved["fullImageArchivedSeeds"]["review"]["ridge"]
    repeat = stability["validation"]["review"]["all"]
    full = saved["fullImageArchivedOutline"]["review"]["ridge"]
    experimental = stability["cambridgeLive"]["review"]["ridge"]
    native = cam["metrics"]["review"]["ridge"]
    if not all(
        d["registrationSha256"] == digest(model.REGISTRATION)
        for d in (old, new, local, cam, stability, paired_train)
    ):
        raise ValueError("The scores refer to different model registrations")

    def ab(stat, k, d=0):
        return f"{stat['before'][k]:,.{d}f} → {stat['after'][k]:,.{d}f}"

    def pct(stat):
        a, b = stat["before"], stat["after"]
        return (
            f"{100 * a['coveredM'] / a['markedM']:.1f}% → {100 * b['coveredM'] / b['markedM']:.1f}%"
            if a["markedM"]
            else "—"
        )

    def heading(q):
        return "\n## " + q + "\n"

    rows = [
        "# Roof-line continuity on native aerials",
        "",
        "The v12 detector follows a ridge, hip or valley along the same visible line, tests its endpoint against roof edges and other folds, and compares competing predictions on their shared span. The scene viewer exposes its automatic drawing and a separate human-review layer. [Open the current Cambridge scene](http://127.0.0.1:3008/scenes?scene=house-30286&object=37ff5c02f77869d5&layer=model&valleys=continuity&crestReview=1&frame=all&lots=all&status=all)",
        "",
        "![Cambridge original aerial with both predictions and the archived ridge strokes](cambridge-comparison.jpg)",
        heading("27 Cambridge Road"),
        "",
        "| Ridge evidence | V11 → V12 |",
        "|---|---:|",
    ]
    c = cam["metrics"]["review"]["ridge"]
    for name, key, d in (
        ("Marked metres covered", "coveredM", 1),
        ("Marked strokes missed", "missed", 0),
        ("Confirmed wrong", "wrong", 0),
        ("Unconfirmed suggestions", "unconfirmed", 0),
        ("Close parallel pairs", "closePairs", 0),
    ):
        rows.append(f"| {name} | {ab(c, key, d)} |")
    for r in cam["ridgeStrokes"]:
        if r["id"] in ("H09", "H17"):
            rows.append(
                f"| {r['id']} covered, of {r['lengthM']:.1f} m | {r['before']['coveredM']:.1f} → {r['after']['coveredM']:.1f} m |"
            )
    a = cam["metrics"]["automatic"]["ridge"]
    rows += [
        "",
        f"The automatic drawing matched {ab(a, 'matched')} of {a['before']['marked']} archived strokes. The Cambridge drawing is partial and unchecked. It is scored separately from the six signed roof edits and uses the original aerial saved under the scene title 29 Cambridge Road. [Per-stroke results](cambridge.json)",
        heading("Why the map and the archived drawing differ"),
        "",
        f"The current scene and archived crop contain identical roof pixels. Their eave outlines overlap by {100 * saved['eaveIoU']:.1f}%. Rerunning the entire model on the full image with the archived eave changes the starting lines. Transferring the native starting lines into the full scene instead reproduces the refined drawing to {saved['fixedSeedMaximumPixelChange']:.4f} pixels. The differences arise before the new continuation and duplicate decisions.",
        "",
        "| Input to the detector | Marked ridge metres, V11 → V12 | Matched strokes | Close parallel pairs |",
        "|---|---:|---:|---:|",
        *[
            f"| {label} | {ab(row, 'coveredM', 1)} | {ab(row, 'matched')} | {ab(row, 'closePairs')} |"
            for label, row in (
                ("Archived crop and eave", native),
                ("Full aerial, same eave", full),
                ("Full aerial, current saved eave", live),
                ("Full aerial, same eave and same starting lines", fixed),
            )
        ],
        "",
        f"A separate experiment used the same two-metre margin around a roof each time it generated starting lines. On {stability['validationRoofs']} validation roofs, repeatable drawings across two frames rose from {stability['rawIdentical']} to {stability['collarIdentical']}. It recovered {experimental['after']['coveredM']:.1f} marked ridge metres on the live Cambridge outline. Validation review matches fell from {repeat['before']['matched']} to {repeat['after']['matched']}, and covered length fell from {repeat['before']['coveredM']:.1f} to {repeat['after']['coveredM']:.1f} m. The fixed-margin variant remains an experiment. The reproducible training target is to recover the same marked fold under different image margins and plausible eave edits. [Paired crop experiment](crop-stability.json)",
        heading("Before and after against roof annotations"),
        "",
        "All three fold types are included below. A one-to-one stroke match requires alignment within 0.5 m and 10 degrees, with at least half the length of both strokes covered. Marked length counts a duplicated stroke once. A false positive on a complete Swiss survey is any unmatched prediction. On partial references only contradictory evidence counts as a confirmed error. [Matching code](../../../scripts/ml/experiments/roof_benchmark/reviews.py)",
        "",
        "| Set and drawing | Marked length covered | Missed strokes | Confirmed false positives | Pairs on same reference | Pairs on distinct references | All close pairs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    cohorts = [
        ("Signed Mooroolbark edits", local),
        ("Earlier Bern and Christchurch test roofs", old),
        ("Additional Bern and Christchurch roofs", new),
    ]
    for name, q in cohorts:
        n = len(q["roofs"]) if isinstance(q["roofs"], list) else q["roofs"]
        for t in ("automatic", "review"):
            s = q["totals"][t]["all"]
            rows.append(
                f"| {name} ({n:,}), {t} | {pct(s)} | {ab(s, 'missed')} | {ab(s, 'wrong')} | {ab(s, 'sameReference')} | {ab(s, 'separateReferences')} | {ab(s, 'closePairs')} |"
            )
    rows.extend(
        [
            heading("How far the ends fall short or run past"),
            "",
            "These measures use only reference strokes matched in both drawings. Each endpoint is projected onto the reference direction. An endpoint that falls short contributes to shortfall, and one that runs past contributes to overrun. Separately, marked length above includes strokes which one detector misses entirely.",
            "",
            "| Set and drawing | Common ends | Total shortfall, m | Total overrun, m |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, q in cohorts:
        for t in ("automatic", "review"):
            s = q["totals"][t]["all"]
            rows.append(
                f"| {name}, {t} | {s['commonMarkedEnds']:,} | {s['shortBeforeM']:,.1f} → {s['shortAfterM']:,.1f} | {s['overBeforeM']:,.1f} → {s['overAfterM']:,.1f} |"
            )
    rows += [
        heading("Independent roof and endpoint checks"),
        "",
        f"The additional sample contains {new['byRegion']['Bern']['roofs']} Bern roofs from a separate 2021 survey sheet and {new['byRegion']['Christchurch']['roofs']} Christchurch roofs from the next two registered aerial and laser windows. The first northward Swiss tile had no complete reference roof. Two additional tiles from the same survey sheet provided the Swiss examples. Geography was fixed before test scoring. The Christchurch windows came from a previous valley benchmark. The split checks physical roof IDs against training, calibration and earlier crest tests. [Additional test](additional.json) · [Regression set](regression.json) · [Signed edits](local.json)",
        "",
        "In the Swiss endpoint check, one surveyed line per eligible roof and type was selected deterministically. Its last 30% was hidden. The model received only the truncated seed, its roof boundary and aerial. The paired full-length seed tests whether the same policy runs past a correct end. This measures extension given an accurate starting axis, separately from finding the fold in the first place.",
        "",
        "| Fold | Paired seeds | Missing length after truncation, m | Still missing after model, m | Recovery overshoot, m | Overshoot on intact controls, m |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ctrl = new["endpointChallenge"]
    for k in model.KINDS:
        u = ctrl.get("shortened-" + k)
        if u:
            f = ctrl["full-" + k]
            rows.append(
                f"| {k} | {u['seeds']} | {u['missingBefore']:.1f} | {u['missingAfter']:.1f} | {u['overshoot']:.1f} | {f['overshoot']:.1f} |"
            )
    rows += [
        heading("Weights, geometry and remaining limits"),
        "",
        f"The four fitted weight groups score the fold centre, continuation beyond a seed, line quality and whether one competing line can safely displace another. They used {learned['trainingRoofs']:,} surveyed training roofs. Calibration used {card['validation']['roofs']:,} different roofs. The competing-line weights saw {examples['actualModelPairs']:,} directed comparisons from actual detector output, {examples['perturbedRivals']:,} perturbed competitors and {examples['distinctSurveyPairDirections']} directions of distinct, closely spaced surveyed folds. [Registered weights, training counts and per-policy validation](../../../scripts/ml/data/fold-model/direct-roof-continuity-v12.json)",
        "",
        "Both pixel heads have an exact zero weight on distance from the seed. The continuation head weights a narrow ridge cap at +24.00, agreement with the seed cap at +17.92, and a change in material at −7.63. These coefficients act on different measured features, so their magnitudes depend on feature scale. An optical seam can continue while the ridge cap or the transition between two roof faces remains consistent. A line stops at its roof boundary, a courtyard, a crossing or sustained loss of evidence. Extending a ridge through a junction requires evidence on the far side. The old junction stays in the drawing. A short noise gap can be bridged.",
        "",
        "Two close lines may lie on separate wings or either side of a roof step. Cancellation is directional and limited to the shared span. Visible separate peaks, an intervening fold, an intervening courtyard and unresolved wide separations protect both lines. Remaining visible tails can survive cancellation. Close pairs in the table are geometric candidates. Same-reference pairs are the subset independently assigned to one labelled fold, using a 0.75 m tolerance and a 0.23 m margin over the next possible reference.",
        "",
        f"The training pack contains {paired_train['roofs']} survey-labelled training roofs, including {paired_train['different']} where the two image margins produced different review drawings. Each record includes both sets of native-pixel proposals, the common surveyed ridges, hips and valleys, roof boundaries, crop coordinates and an image checksum. This makes it possible to train the starting-line detector on the same fold across frames, including examples that already agree. [Training pack manifest](crop-training.json) · [Paired candidates and labels](crop-training-pairs.json.gz)",
        "",
        "The next training examples should mark both incident roof faces, the true endpoint and whether a visible neighbour is the other edge of one cap or a separate elevation step. Pairing these marks with height or an oblique view would help resolve the cases a single overhead photo leaves ambiguous. The ridge and step distinction follows the roofing glossary and the surveyed roof-topology literature. [NZ Metal Roofing Manufacturers glossary](https://www.metalroofing.org.nz/copfull/glossary) · [Research on roof topology and height discontinuities](https://www.mdpi.com/2072-4292/9/4/354)",
        "",
        "Predictions on the eight frozen Fieldwork aerials are saved locally for prospective human comparison. [Blind predictions](fieldwork-blind.json)",
    ]
    if blind["checkpointSha256"] != card["checkpointSha256"]:
        raise ValueError("Blind predictions use another checkpoint")
    (REPORT / "README.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    render()
    summary()
