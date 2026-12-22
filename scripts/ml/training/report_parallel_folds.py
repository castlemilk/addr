"""Render the exact scored drawings and archive each lost test reference for a fresh review."""

import csv
import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from .. import roof_parallel_folds as model
from ..valley_trace_examples import font
from .batch_valley_network import link
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import BASE, REPORT, records, saved
from .report_valley_network import line, native, title

COLORS = {"ridge": "#8cedc1", "hip": "#80c5ef", "valley": "#ec9bff"}


def panel(drawing, source, center, extent, dims, marks):
    w, h = dims
    scale = min((w - 26) / max(extent[0], 1), (h - 22) / max(extent[1], 1))
    origin = center - np.array([w, h]) / (2 * scale)
    image = source.transform(
        dims,
        Image.Transform.AFFINE,
        (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
        Image.Resampling.BILINEAR,
    )
    if drawing is None:
        return image
    d = ImageDraw.Draw(image)
    for r in drawing:
        a, b = (np.asarray(r["points"]) - origin) * scale
        k = r["kind"]
        line(d, a, b, COLORS[k], 2 if k == "hip" else 3, (7, 4) if k == "valley" else None)
    for p in marks:
        a, b = (np.asarray(p) - origin) * scale
        line(d, a, b, "#ffe3a1", 1, (4, 4))
    return image


def plate(examples, path, heading, subhead, legend):
    w, h = 365, 208
    pad, gap = 17, 9
    row_h = h + 42
    plate = Image.new(
        "RGB", (2 * pad + 3 * w + 2 * gap, 104 + row_h * len(examples) + 38), "#15211e"
    )
    d = ImageDraw.Draw(plate)
    d.text((pad, 11), heading, font=font(25, True), fill="#f3f8f4")
    d.text((pad, 45), subhead, font=font(15), fill="#ccded4")
    for i, col in enumerate(
        ("Original aerial", "Previous model · v14", "Parallel-line review · v15")
    ):
        d.text((pad + i * (w + gap), 78), col, font=font(17, True), fill="#e6f4eb")
    for j, (label, img, focus, old, new, marks) in enumerate(examples):
        y = 104 + j * row_h
        d.text((pad, y), label, font=font(16, True), fill="#f1f6f3")
        coords = np.reshape(focus, (-1, 2))
        lo, hi = coords.min(0), coords.max(0)
        for i, drawn in enumerate((None, old, new)):
            view = panel(drawn, img, (lo + hi) / 2, (hi - lo) * 1.14, (w, h), marks)
            plate.paste(view, (pad + i * (w + gap), y + 27))
    d.text((pad, plate.height - 31), legend, font=font(15), fill="#d9e8e0")
    plate.save(path, quality=94, subsampling=0)


def suburb_gallery(signed, changes, sources):
    row = next(r for r in signed if r["scene"] == "house-30286")
    img, outline = native(row["scene"], row["object"], row["source"])
    old, new = [row[k]["reviewCrests"]["lines"] for k in ("before", "after")]
    valleys = {
        a[k]
        for a in row["review"]["withdrawals"]
        if a["keptKind"] == "valley"
        for k in ("kept", "withdrawn")
    }
    focus = np.asarray([r["points"] for r in old if r["id"] in valleys]).reshape(-1, 2)
    focus_lo, focus_hi = focus.min(0), focus.max(0)
    examples = [
        ("29 Cambridge Road · whole roof", img, outline, old, new, []),
        ("29 Cambridge Road · valley detail", img, [focus_lo - 8, focus_hi + 8], old, new, []),
    ]
    # A separate suburb example with a photo-supported valley and one unambiguous before/after comparison.
    candidates = sorted(
        (
            r
            for r in changes
            if r["review"]["decisions"]
            and not r["review"]["afterPairs"]
            and any(d["keptKind"] == "valley" for d in r["review"]["decisions"])
        ),
        key=lambda r: r["address"],
    )
    if candidates:
        ex = max(
            candidates,
            key=lambda r: max(
                d["nativeSupport"][0] - d["nativeSupport"][1] for d in r["review"]["decisions"]
            ),
        )
        earlier = next(
            x for x in sources if (x["scene"], x["object"]) == (ex["scene"], ex["object"])
        )
        img, ring = native(ex["scene"], ex["object"], ex["photo"])
        rows = earlier["review"]["lines"]
        removed = {x["withdrawn"] for x in ex["review"]["decisions"]}
        examples.append(
            (
                title(ex["address"]) + " · separate batch example, awaiting human review",
                img,
                ring,
                rows,
                [r for r in rows if r["id"] not in removed],
                [],
            )
        )
    plate(
        examples,
        REPORT / "parallel-comparison.jpg",
        "Parallel roof lines in Mooroolbark",
        "The same aerial crop and scale in each column. Both drawings include lower-confidence candidates.",
        "Green ridges     ·     Blue hips     ·     Dashed purple valleys",
    )
    return (
        (title(ex["address"]), link(ex["scene"], ex["object"], model="distinct"))
        if candidates
        else None
    )


def lost_examples(test_roofs):
    by_area = defaultdict(list)
    for r in test_roofs:
        lost = [(k, idx) for k in model.KINDS for idx in r["review"][k]["lost"]]
        if lost:
            by_area[(r["split"], tuple(r["area"]))].append((r, lost))
    examples = []
    notes = []
    for (split, area), rows in by_area.items():
        wanted = {r["id"]: (r, lost) for r, lost in rows}
        for uid, photo, _roof, _g, refs, _clf, old in records(split, area):
            if uid not in wanted:
                continue
            r, lost = wanted.pop(uid)
            decisions = r["review"]["withdrawals"]
            for k, idx in lost:
                ds = [d for d in decisions if d["withdrawnKind"] == k]
                ids = {d[name] for d in ds for name in ("kept", "withdrawn")}
                disputed = [v for v in old["reviewCrests"]["lines"] if v["id"] in ids]
                dropped = {d["withdrawn"] for d in ds}
                retained = [v for v in disputed if v["id"] not in dropped]
                ref = refs[k][idx]
                focus = np.concatenate(
                    [np.asarray(ref), *[np.asarray(v["points"]) for v in disputed]]
                )
                label = f"{r['region']} · surveyed {k} · roof {uid.removeprefix('ID_')[:8]}"
                examples.append((label, photo, focus, disputed, retained, [ref]))
                notes.append(
                    f"| {r['region']} {uid.removeprefix('ID_')[:8]} | {k} | {ds[0]['gapM']:.2f} m | {ds[0]['evidence']} |"
                )
            if not wanted:
                break
        if wanted:
            raise ValueError("Missing held-out image")
    if examples:
        plate(
            examples,
            REPORT / "held-out-misses.jpg",
            "Where the model removed a measured fold",
            "Each row shows the competing lines on the original test aerial. The fine gold dashes mark the surveyed fold.",
            "Green ridges     ·     Dashed purple valleys     ·     Gold survey reference",
        )
    return notes


def review_sample(changes, sources, held_photos):
    """Sample different gaps and fold types on distinct aerials, keeping signed examples out."""
    pools = defaultdict(list)
    for r in changes:
        if r["photo"] in held_photos:
            continue
        for p in r["review"]["pending"]:
            a, b = p["kinds"]
            group = a if a == b else "mixed"
            pools[group].append((p, r))
    sources = {(r["scene"], r["object"]): r for r in sources}
    chosen = []
    seen = set(held_photos)
    for kind, size in (("hip", 4), ("ridge", 4), ("valley", 2), ("mixed", 2)):
        group = pools[kind]
        if not group:
            continue
        gaps = [p["gapM"] for p, _ in group]
        for target in np.quantile(gaps, (np.arange(size) + 0.5) / size):
            available = [(p, r) for p, r in group if r["photo"] not in seen]
            if not available:
                break
            p, r = min(
                available,
                key=lambda item: (
                    abs(item[0]["gapM"] - target),
                    item[1]["address"],
                    tuple(item[0]["lines"]),
                ),
            )
            original = sources[r["scene"], r["object"]]
            axes = {line["id"]: line["points"] for line in original["review"]["lines"]}
            a, b = p["lines"]
            seen.add(r["photo"])
            chosen.append(
                [
                    r["address"],
                    kind,
                    "/".join(p["kinds"]),
                    p["gapM"],
                    a,
                    b,
                    json.dumps(axes[a]),
                    json.dumps(axes[b]),
                    r["photo"],
                    r["object"],
                    link(r["scene"], r["object"], model="distinct"),
                    "",
                    "",
                ]
            )
    with (REPORT / "next-human-checks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "address",
                "sample_group",
                "predicted_types",
                "separation_m",
                "line_a",
                "line_b",
                "a_original_pixels",
                "b_original_pixels",
                "source_photo_sha256",
                "object",
                "open_drawing",
                "human_decision",
                "notes",
            ]
        )
        writer.writerows(chosen)
    return len(chosen)


def value(v):
    return f"{v:,.2f}" if isinstance(v, float) else f"{v:,}"


def change(counts, field):
    return " → ".join(value(counts[side][field]) for side in ("before", "after"))


def score_table(section):
    lines = [
        "| Drawing | Fold | Matched | Missed | Confirmed false | Unconfirmed | Marked length covered |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tier in ("automatic", "review"):
        for k in model.KINDS:
            v = section[tier][k]
            lines.append(
                f"| {tier.title()} | {k.title()} | "
                + " | ".join(
                    change(v, key)
                    for key in ("matched", "missed", "wrong", "unconfirmed", "coveredM")
                )
                + " m |"
            )
    return lines


def main():
    human = read(REPORT / "human-edits.json")
    region = read(REPORT / "held-out.json")
    town = read(REPORT / "mooroolbark.json")
    for data in (human, region, town):
        if data["registration"] != digest(model.REGISTRATION):
            raise ValueError("Report mixes different models")
    if (
        digest(REPORT / "held-out-roofs.json.gz") != region["ledger"]
        or digest(REPORT / "mooroolbark-changes.json.gz") != town["ledger"]
    ):
        raise ValueError("The roof register or scored drawings changed")
    card = read(model.REGISTRATION)
    changes = saved(REPORT / "mooroolbark-changes.json.gz")["items"]
    sources = saved(BASE / "mooroolbark-drawings.json.gz")["items"]
    archive = read(REPORT / "cambridge.json")
    sampled = review_sample(
        changes, sources, {r["source"] for r in human["roofs"]} | {archive["source"]}
    )
    other = suburb_gallery(human["roofs"], changes, sources)
    failures = lost_examples(saved(REPORT / "held-out-roofs.json.gz"))
    t = town["review"]
    h = region["totals"]["review"]
    ht = human["totals"]["review"]
    out = [
        "# Parallel ridges, hips and valleys",
        "",
        "Version 15 is available as a review option in Scenes. On the signed 29 Cambridge Road drawing it resolves two pairs of ridges and one pair of valleys. The original and current drawings use identical coordinates for every retained line and apex.",
        "",
        "![Original aerials beside both scored drawings](parallel-comparison.jpg)",
        "",
        "## What changed",
        "",
        "The earlier model could draw a long ridge across a roof wing and also draw the shorter ridges that meet at the same junction. The new model samples the two eaves at five positions and checks which ridge follows the wing centre. It can follow a ridge through an adjoining segment before deciding whether a longer line overshoots the junction. The valley check compares each candidate against the visible seam over the shared interval and along the full line. Where the evidence is inconclusive, the viewer marks both lines with an amber diamond.",
        "",
        f"The pair classifier was fitted on {card['training']['roofs']:,} roofs and {card['training']['observations']:,} labelled comparisons. These include detector errors, deliberately offset lines and measured neighbouring folds. A further {card['training']['unknown']:,} unlabelled comparisons were excluded. On {card['validation']['roofs']:,} separate validation roofs, all {card['validation']['surveyedNeighbourPairs']} surveyed close pairs survived. The connected-wing rule was developed using the Cambridge failure. Its independent validation produced the same aggregate result as switching that rule off.",
        "",
        "## Signed Mooroolbark edits",
        "",
        "Five of the six signed roofs have partial annotations. The comparison gives a separate count for predictions the available marks cannot classify. Covered length measures metres of a reference line within the existing geometric tolerance.",
        "",
        *score_table(human["totals"]),
        "",
        f"Review valleys reaching the correct roof edge went from {change(ht['valley'], 'reachingCorrectEave')} out of {ht['valley']['after']['referenceTips']}. The signed Cambridge roof loses 2.07 m of partial ridge coverage and keeps its one strict valley match. Five of its six marked valleys still need recovery. On the separate, unchecked 27 Cambridge archive one hip/ridge pair 1.04 m apart still needs a human decision. [Archived comparison](cambridge.json)",
        "",
        "| Signed roof | Close pairs | Marked valleys matched |",
        "|---|---:|---:|",
    ]
    for r in human["roofs"]:
        name = (
            title(r["address"])
            if "tile" not in r["address"]
            else "Shared aerial, building " + r["object"][:8]
        )
        url = link(
            r["scene"],
            r["object"],
            status="superseded" if r["scene"].startswith("roof_training_250") else "all",
            model="distinct",
        )
        pairs = r["review"]["closePairs"]
        v = r["review"]["valley"]
        out.append(
            f"| [{name}]({url}) | {pairs['before']} → {pairs['after']} | {change(v, 'matched')} of {v['after']['marked']} |"
        )
    out += [
        "",
        "## Held-out roofs",
        "",
        f"The frozen detector was replayed on the same {region['roofs']:,} roofs in Bern and Christchurch. Their buildings were excluded from fitting and validation. Bern has complete surveyed folds. Christchurch combines independent height measurements with the available image-supported reference axes. Counts refer to the same roofs and matching rules in both versions.",
        "",
        *score_table(region["totals"]),
        "",
        f"Across the review drawings, close pairs went from {h['closePairs']['before']} to {h['closePairs']['after']}. Review valleys reaching the correct eave went from {change(h['valley'], 'reachingCorrectEave')} out of {h['valley']['after']['referenceTips']}. A separate test passed surveyed neighbouring folds through the model directly. Both lines survived in {region['surveyedNeighbours'] - region['damagedNeighbours']} of {region['surveyedNeighbours']} pairs.",
        "",
        "Two previously matched test references disappeared from the review drawings. The Bern ridge favoured by the classifier and the Bern valley favoured by the aerial each displaced a line that matched the independent survey. Before advancing the review model, these failure types need fresh development examples with the ridge junction or valley endpoint marked, followed by another independent test. [Original aerials and the lost survey matches](held-out-misses.jpg)",
        "",
        "| Roof | Missing fold | Gap | Basis of withdrawal |",
        "|---|---|---:|---|",
        *failures,
        "",
        "The automatic drawings retained every previous strict test match. Their valley coverage fell by 0.17 m. [Scores by region and split](held-out.json) · [Per-roof measurements](held-out-roofs.json.gz)",
        "",
        "## Suburb coverage",
        "",
        f"The run covered {town['roofs']:,} individually mapped roofs on {town['aerials']} original aerials. Version 15 removed {t['withdrawn']} review lines on {t['changedRoofs']} roofs. Close review pairs fell from {t['closePairs']['before']:,} to {t['closePairs']['after']:,}. Of those remaining, {t['pending']:,} have an amber check. Other close pairs have evidence of separate surfaces. Both versions draw a review valley on {t['roofsWithValleys']['after']:,} roofs. These are coverage counts. Independent local accuracy is measurable only where a human marked the folds.",
        "",
        f"The next {sampled} checks span different gaps, fold types and original aerials. For each pair, record whether line A, line B, both, or neither follows the surface, or mark it unclear. The coordinates and original photos remain linked for tracing endpoint corrections. [Next human checks](next-human-checks.csv)",
        "",
        "[Every address and its live drawing](mooroolbark-addresses.csv) · [Changes keyed to the previous drawings](mooroolbark-changes.json.gz) · [Model weights and operating point](../../../scripts/ml/data/fold-model/parallel-folds-v15.json)",
    ]
    if other:
        out += ["", f"[Open the second suburb example at {other[0]}]({other[1]})"]
    out += [
        "",
        "To reproduce the model, run `task property:roof-network:train-parallel-folds` and then `task property:roof-network:evaluate-parallel-folds`.",
        "",
    ]
    (REPORT / "README.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
