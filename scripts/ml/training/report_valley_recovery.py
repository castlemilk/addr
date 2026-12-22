"""Compare valley failures on registered photos and the fixed local and survey drawings."""

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import roof_valley_recovery as model
from ..valley_trace_examples import font
from .batch_valley_recovery import url
from .continuity_cases import cases
from .evaluate_roof_crests import read
from .evaluate_valley_network import summed
from .evaluate_valley_recovery import changes, deployed
from .fit_valley_recovery import REPORT
from .prepare_direct_valleys import digest
from .report_valley_network import line, native, table_pair, title


def name(row):
    if " · tile " in row["address"]:
        return "Shared aerial, building " + row["object"][:8]
    return title(row["address"])


def scene_link(row):
    history = Path("data/scenes") / row["scene"] / "review.json"
    superseded = history.exists() and any(
        r["id"] == row["object"] and r["status"] == "superseded" for r in read(history)["objects"]
    )
    return url(row["scene"], row["object"], status="superseded" if superseded else "all")


def valleys(layer):
    return [r["points"] for r in layer["lines"] if r["kind"] == "valley"]


def signed_example(row, detail):
    image, ring = native(row["scene"], row["object"], row["source"])
    focus = [row["refs"][i] for i in row["review"]["recovered"]] if detail else row["refs"]
    return dict(
        title=name(row) + (" · recovered branch detail" if detail else ""),
        image=image,
        focus=focus if focus else ring,
        reference=row["refs"],
        before=valleys(row["before"]["reviewCrests"]),
        after=valleys(row["after"]["reviewCrests"]),
        min_span=62 if detail else 85,
    )


def survey_example(ledger, card, weights):
    # Pick the first surveyed failure corrected without losing any matched valley.
    # Order and criteria apply after scoring and have no role in model selection.
    entry = next(
        (
            r
            for r in ledger
            if r["region"] == "Bern"
            and r["review"]["before"]["wrong"] > r["review"]["after"]["wrong"]
            and not r["review"]["lost"]
        ),
        None,
    )
    if entry is None:
        return None
    for uid, image, roof, g, refs, clf in cases(entry["area"]):
        if uid != entry["id"]:
            continue
        before = model.prior.predict(image, roof, g)
        after = model.refine(image, roof, g, before, card, weights)
        if changes(before, after, refs, roof, g, True, clf)["review"] != entry["review"]:
            raise ValueError("Survey example differs from the frozen scores")
        old, new = entry["review"]["before"]["wrong"], entry["review"]["after"]["wrong"]
        dropped = set(after["reviewCrests"]["withdrawnValleys"])
        focus = [r["points"] for r in before["reviewCrests"]["lines"] if r["id"] in dropped]
        return dict(
            title=f"Bern · surveyed roof detail · false valley count fell from {old} to {new}",
            image=image,
            focus=focus if focus else np.array(roof.exterior.coords),
            reference=refs["valley"],
            before=valleys(before["reviewCrests"]),
            after=valleys(after["reviewCrests"]),
            min_span=45,
        )
    raise ValueError("Survey example disappeared")


def figure(examples):
    width, height, pad, gutter = 277, 180, 18, 10
    stride = height + 35
    plate = Image.new(
        "RGB", (2 * pad + 3 * width + 2 * gutter, 80 + stride * len(examples) + 24), "#f1f1eb"
    )
    ink = ImageDraw.Draw(plate)
    ink.text((pad, 10), "Roof valleys on the same aerial", font=font(24, True), fill="#142e28")
    for j, label in enumerate(
        ("Reference valleys", "Previous drawing · v13", "Review drawing · v14")
    ):
        ink.text((pad + j * (width + gutter), 52), label, font=font(16, True), fill="#29473e")
    for i, ex in enumerate(examples):
        y = 78 + i * stride
        ink.text((pad, y), ex["title"], font=font(14, True), fill="#243b35")
        pts = np.asarray(ex["focus"]).reshape(-1, 2)
        lo, hi = pts.min(0), pts.max(0)
        size = np.maximum(hi - lo, ex["min_span"]) * 1.18
        scale = min(width / size[0], height / size[1])
        origin = (lo + hi) / 2 - np.array([width, height]) / (2 * scale)
        tile = ex["image"].transform(
            (width, height),
            Image.Transform.AFFINE,
            (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
            Image.Resampling.BILINEAR,
        )
        for j, key in enumerate(("reference", "before", "after")):
            preview = tile.copy()
            draw = ImageDraw.Draw(preview)
            for segment in ex[key]:
                a, b = (np.asarray(segment) - origin) * scale
                line(draw, a, b, "#ffe775" if j == 0 else "#efb3ff", 3, None if j == 0 else (7, 3))
            plate.paste(preview, (pad + j * (width + gutter), y + 23))
    ink.text(
        (pad, plate.height - 25),
        "Gold shows marked valleys. Purple dashes show the model drawing with review suggestions included.",
        font=font(13),
        fill="#38564c",
    )
    plate.save(REPORT / "valley-failures.jpg", quality=94, subsampling=0)


def score_row(label, scoring):
    b = scoring["before"]
    return (
        "| "
        + " | ".join(
            [
                label,
                table_pair(scoring, "missed"),
                table_pair(scoring, "wrong"),
                table_pair(scoring, "unconfirmed"),
                f"{table_pair(scoring, 'coveredM', 1)} / {b['markedM']:,.1f}",
                f"{table_pair(scoring, 'reachingCorrectEave')} / {b['referenceTips']:,}",
            ]
        )
        + " |"
    )


def main():
    card, weights = deployed()
    local, test, batch, archive = [
        read(REPORT / (file + ".json"))
        for file in ("human-edits", "held-out", "mooroolbark", "cambridge")
    ]
    manchester = read(REPORT / "manchester.json")
    per_roof = REPORT / "held-out-roofs.json.gz"
    drawings = REPORT / "mooroolbark-drawings.json.gz"
    if (
        any(
            x["registration"] != digest(model.REGISTRATION)
            for x in (local, test, batch, archive, manchester)
        )
        or digest(per_roof) != test["perRoofSha256"]
        or digest(drawings) != batch["drawingsSha256"]
    ):
        raise ValueError("Reports use different weights or drawings")
    with gzip.open(per_roof, "rt") as f:
        ledger = json.load(f)
    rows = local["roofs"]
    greenville, cambridge = (
        next(r for r in rows if r["address"].startswith(street))
        for street in ("7 GREENVILLE", "29 CAMBRIDGE")
    )
    examples = [signed_example(greenville, False), signed_example(cambridge, True)]
    surveyed = survey_example(ledger, card, weights)
    if surveyed:
        examples.append(surveyed)
    figure(examples)
    report = [
        "# Roof valley recovery in Mooroolbark",
        "",
        "The new selector rechecks existing valleys against the original aerial, scores alternative seams and removes weak predictions. A recurring pair of diagonal returns at opposite ends of a ridge can support a review suggestion when one arm already has a predicted valley. A proposed line that crosses an existing fold or duplicates a discarded alignment is withheld. At an eave, the model clips subpixel rounding overshoots to the outline.",
        "",
        "![Reference and two model drawings on the same images](valley-failures.jpg)",
        "",
        "## Accuracy against frozen marks",
        "",
        "Both columns use the same images, roof outlines, reference lines and one-to-one matching. A strict match is within 0.5 m and 10° and covers at least half of both lines. Covered length also credits partial overlap. The eave count requires the matched branch to arrive at the correct marked roof edge. Five of the six Mooroolbark edits are partial. A prediction without sufficient evidence to call it wrong is counted as unconfirmed. Bern has complete surveys. Christchurch uses laser measurements.",
        "",
        "| Sample and drawing | Misses, v13 → v14 | Confirmed false positives | Unconfirmed | Covered / marked metres | Correct / marked eave ends |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    scales = [
        ("Six signed Mooroolbark roofs", local["totals"]),
        (f"All {test['roofs']:,} held-out roofs", test["totals"]),
    ]
    scales.extend(
        (f"{part['roofs']:,} {k} roofs", part["totals"]) for k, part in test["sets"].items()
    )
    for area in ("Bern", "Christchurch"):
        from_area = [r for r in ledger if r["region"] == area]
        scales.append((f"{len(from_area):,} {area} roofs", summed(from_area)))
    scales.append(("27 Cambridge, unchecked archive", archive))
    for label, tiers in scales:
        for key in ("automatic", "review"):
            report.append(score_row(label + " · " + key, tiers[key]))
    gross = test["branchChanges"]
    report.extend(
        [
            "",
            f"Across the held-out areas the automatic drawing gains {gross['automatic']['recovered']} branch matches and loses {gross['automatic']['lost']}. The review drawing gains {gross['review']['recovered']} and loses {gross['review']['lost']}. The 27 Cambridge crop has its own archived, partial reference. [Regional results](held-out.json) · [Per-roof changes](held-out-roofs.json.gz) · [27 Cambridge](cambridge.json)",
            "",
            "## The six human-edited roofs",
            "",
            "| Review drawing | Marked | Matches, v13 → v14 | Confirmed false positives | Covered / marked metres | Correct / marked eave ends |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        result = row["review"]
        b = result["before"]
        report.append(
            f"| [{name(row)}]({scene_link(row)}) | {b['marked']} | {table_pair(result, 'matched')} | {table_pair(result, 'wrong')} | {table_pair(result, 'coveredM', 2)} / {b['markedM']:.2f} | {table_pair(result, 'reachingCorrectEave')} / {b['referenceTips']} |"
        )
    failures = Counter(z["stage"] for row in rows for z in row["branches"] if not z["after"])
    for flagged in rows:
        pairs = flagged["parallelValleysForReview"]["review"]
        if pairs:
            gaps = ", ".join(f"{pair['gapM']:.2f} m" for pair in pairs)
            report.extend(
                [
                    "",
                    f"At {name(flagged)}, the viewer marks close valley lines with an amber diamond. Their measured separation is {gaps}. The aerial gives too little evidence to distinguish separate troughs there.",
                ]
            )
    match = manchester["matchedLocations"]
    stages = [match[s]["review"] for s in ("before", "after")]
    focus = " and ".join(
        f"{model} {'matches' if 'middle-west-return' in group else 'misses'} it"
        for model, group in zip(("v13", "v14"), stages, strict=True)
    )
    causes = ", ".join(f"{stage} ({n})" for stage, n in failures.most_common())
    report.extend(
        [
            "",
            "The audit records the earlier and current match and the highest-scoring candidate for each mark. Reasons for missing a local valley were recorded for every branch. "
            + causes.capitalize()
            + ". [Per-branch audit and exact drawings](human-edits.json)",
            "",
            f"At 255A Manchester Road the review drawing matches {len(stages[0])} → {len(stages[1])} of {manchester['seams']} previously traced seam locations. For the middle-west return, {focus}. Their fold types still need a human decision. The signed accuracy totals use the six roofs above. [Manchester drawing]({url(manchester['scene'], manchester['object'])}) · [Assisted comparison](manchester.json)",
            "",
            "## Address coverage",
            "",
            f"The batch rechecked {batch['roofs']:,} address-linked roofs across {batch['scenes']} original Mooroolbark aerials. The frozen register requires one address pin, a complete roof in the photo, and at least 70% outline overlap. Coverage counts where a valley is drawn. The accuracy tables use the signed and measured samples, including roofs with a complete survey that records zero valleys.",
            "",
            "| Drawing | Roofs with valleys, v13 → v14 | Valleys drawn, v13 → v14 | First valley | Last valley withdrawn | Added / withdrawn lines |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("automatic", "review"):
        b = batch[key]
        report.append(
            f"| {key.title()} | {b['previousRoofs']:,} → {b['roofs']:,} | {b['previousLines']:,} → {b['lines']:,} | {b['firstValley']:,} | {b['lostLastValley']:,} | {b['added']:,} / {b['withdrawn']:,} |"
        )
    trained = card["training"]
    report.extend(
        [
            "",
            f"The verifier learned from {trained['roofs']:,} training roofs with {trained['positive']:,} positive and {trained['negative']:,} negative labelled candidate observations. Fitting excluded {trained['unknown']:,} observations with unknown labels. Automatic and review cutoffs were selected on {card['calibration']['roofs']:,} separate roofs. Regional test buildings were excluded from fitting and cutoff selection. The signed Mooroolbark examples were used to diagnose failures. [Weights and calibration](../../../scripts/ml/data/fold-model/valley-recovery-v14.json)",
            "",
            "The address register links to the exact model drawing for each property. [Address list](mooroolbark-addresses.csv) · [Source-bound drawings](mooroolbark-drawings.json.gz)",
            "",
            "To reproduce the release, run `task property:roof-network:train-valley-recovery` and then `task property:roof-network:evaluate-valley-recovery`.",
        ]
    )
    (REPORT / "README.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
