"""Show exactly which close axes survived, with the original pixels and separate survey targets."""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from .. import roof_fold_review as model
from ..scene_training import atomic_json, atomic_text
from ..valley_trace_examples import font
from . import confirm_fold_safeguard as confirmation
from .evaluate_fold_consensus import FINAL as REPORT
from .evaluate_fold_consensus import FINAL_STAGES, guarded_versions
from .evaluate_roof_crests import read
from .fit_fold_endpoints import iterator
from .prepare_direct_valleys import digest
from .prepare_fold_consensus import records
from .prepare_parallel_folds import saved
from .report_valley_network import line, native

KINDS = model.prior.KINDS
BEFORE, AFTER = "v15", "v17.1"
C = {"ridge": "#53ffe3", "hip": "#8fc4ff", "valley": "#fc9bff", "reference": "#ffe491"}
NAMES = {
    "previous": "Earlier Bern and Christchurch roofs",
    "extension": "First Bern extension",
    "sealed": "Second Bern extension",
    "blind": "Untouched final Bern tile",
}


def counts(t, stage):
    return tuple(sum(t[k][stage][f] for k in KINDS) for f in ("wrong", "missed", "unconfirmed"))


def diagram(path, heading, subtitle, columns, examples, footer):
    w, h, gap, pad = 288, 184, 8, 16
    page = Image.new(
        "RGB",
        (
            pad * 2 + w * len(columns) + gap * (len(columns) - 1),
            114 + len(examples) * (h + 32) + 32,
        ),
        "#13201e",
    )
    ink = ImageDraw.Draw(page)
    ink.text((pad, 12), heading, font=font(26, True), fill="#f6faf3")
    ink.text((pad, 51), subtitle, font=font(15), fill="#d5e3db")
    for i, label in enumerate(columns):
        ink.text((pad + i * (w + gap), 84), label, font=font(16, True), fill="#e5f1eb")
    for j, (label, img, focus, overlays) in enumerate(examples):
        y = 110 + j * (h + 32)
        ink.text((pad, y), label, font=font(15, True), fill="#eff6f1")
        pts = np.asarray(focus).reshape(-1, 2)
        lo, hi = pts.min(0), pts.max(0)
        extent = (hi - lo) * 1.22 + 6
        scale = min(w / extent[0], h / extent[1])
        origin = (lo + hi) / 2 - np.array([w, h]) / (2 * scale)
        tile = img.convert("RGB").transform(
            (w, h),
            Image.Transform.AFFINE,
            (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
            Image.Resampling.BILINEAR,
        )
        for i, overlay in enumerate(overlays):
            crop = tile.copy()
            pen = ImageDraw.Draw(crop)
            for k, axis in overlay:
                a, b = (np.asarray(axis) - origin) * scale
                line(pen, a, b, C[k], 2, (6, 3) if k == "valley" else None)
                for q in (a, b):
                    pen.ellipse(
                        (q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2), fill=C[k], outline="#17342e"
                    )
            page.paste(crop, (pad + i * (w + gap), y + 24))
    ink.text((pad, page.height - 27), footer, font=font(14), fill="#d4e2da")
    page.save(path, quality=94, subsampling=0)


def disputed_examples(rows):
    needed = defaultdict(list)
    for r in rows:
        for k in KINDS:
            info = r["review"][k]
            for field, side in (("restored", "restored"), ("lostVs15", "new miss")):
                for idx in info[field]:
                    needed[r["split"], tuple(r["area"])].append((r, k, idx, side))
    pictures, notes = [], []
    for (split, job), candidates in needed.items():
        wanted = defaultdict(list)
        for row, kind, idx, status in candidates:
            wanted[row["id"]].append((row, kind, idx, status))
        if split == "blind":
            stream = records(
                job[0],
                work=confirmation.WORK,
                directory=confirmation.DIRECTORY,
                manifest=confirmation.MANIFEST,
            )
        elif split == "sealed":
            stream = records(job[0])
        else:
            stream = iterator(split, job)
        for uid, photo, roof, g, refs, _, base in stream:
            if uid not in wanted:
                continue
            drawings = guarded_versions(photo, roof, g, base)
            for row, k, idx, status in wanted.pop(uid):
                r = row["review"]
                for stage in (BEFORE, AFTER):
                    if (
                        drawings[stage]["reviewCrests"]["parallelResolutions"]
                        != r["decisions"][stage]
                    ):
                        raise ValueError("Pictured pair differs from the scored drawing")
                decisions = r["decisions"][BEFORE if status == "restored" else AFTER]
                ids = {
                    d[key]
                    for d in decisions
                    if d["withdrawnKind"] == k
                    for key in ("kept", "withdrawn")
                }
                axes = {}
                for s in (BEFORE, AFTER):
                    axes[s] = [
                        (v["kind"], v["points"])
                        for v in drawings[s]["reviewCrests"]["lines"]
                        if v["id"] in ids
                    ]
                target = refs[k][idx]
                label = f"{row['region']}  /  {k}  /  {uid.removeprefix('ID_')[:8]}  /  {status}"
                focus = np.vstack([target, *[seg for s in axes.values() for _, seg in s]])
                pictures.append(
                    (label, photo, focus, [[], [("reference", target)], axes[BEFORE], axes[AFTER]])
                )
                notes.append(
                    dict(
                        region=row["region"],
                        id=uid,
                        kind=k,
                        referenceIndex=idx,
                        status=status,
                        g=g,
                        axes=axes,
                        reference=target,
                        coveredM={s: r[k][s]["coveredM"] for s in (BEFORE, AFTER)},
                    )
                )
            if not wanted:
                break
        if wanted:
            raise ValueError("An original aerial is missing")
    pictures.sort(key=lambda ex: (ex[0].startswith("Christchurch"), ex[0]))
    diagram(
        REPORT / "held-out-pairs.jpg",
        "Two recovered folds and one new miss",
        "Each row uses the same aerial, crop and scale. Only the disputed lines are drawn.",
        [
            "Original aerial",
            "Survey or laser reference",
            "Before  /  v15",
            "After  /  guarded review",
        ],
        pictures,
        "Gold · reference     Turquoise · ridge     Pink dashes · valley       Aerials © swisstopo and Environment Canterbury via LINZ (CC BY 4.0 for Christchurch)",
    )
    return notes


def local_examples(rows):
    examples = []
    for address in ("6 Cottage Close", "41A Bellara Drive", "8 Vigano Court"):
        r = next(x for x in rows if x["address"] == address)
        photo, _ = native(r["scene"], r["object"], r["source"])
        before = list(zip(r["kinds"], r["points"], strict=True))
        ids = set(r["lines"])
        after = [(axis["kind"], axis["points"]) for axis in r[AFTER]["lines"] if axis["id"] in ids]
        label = address + ("  /  both kept for review" if len(after) == 2 else "  /  one line kept")
        examples.append((label, photo, r["points"], [[], before, after]))
    diagram(
        REPORT / "mooroolbark-pairs.jpg",
        "Three of the twelve flagged pairs",
        "Original source pixels. These local choices are awaiting human labels.",
        ["Original aerial", "Before  /  v15", "After  /  guarded review"],
        examples,
        "Turquoise  ·  ridge       Dashed pink  ·  valley       Dots  ·  line ends",
    )


def main():
    file = REPORT / "held-out-roofs.json.gz"
    result = read(REPORT / "held-out.json")
    local = read(REPORT / "flagged-results.json")
    signed = read(REPORT / "human-edits.json")
    if result["ledger"] != digest(file) or {
        result["registration"],
        local["registration"],
        signed["registration"],
    } != {digest(model.REGISTRATION)}:
        raise ValueError("Report inputs are from different models")
    sets = result["sets"]
    rows = saved(file)
    examples = disputed_examples(rows)
    atomic_json(
        REPORT / "changed-reference-matches.json",
        dict(registration=result["registration"], roofs=examples),
    )
    local_examples(local["roofs"])

    def total(tier, stage):
        return tuple(
            map(sum, zip(*(counts(s["totals"][tier], stage) for s in sets.values()), strict=True))
        )

    before, after = total("review", BEFORE), total("review", AFTER)
    n = len(rows)
    pieces = [
        "# Parallel roof lines after endpoint review",
        f"The revised review drawing recovers the Bern ridge and valley that v15 dropped. Across {n:,} held-out roofs, confirmed false positives change from {before[0]:,} to {after[0]:,} and missed reference lines from {before[1]:,} to {after[1]:,}. A newly missed ridge in Christchurch offsets the recovered Bern ridge. This release is available as an optional drawing in Scenes.",
        "## Held-out comparisons",
        "These figures include lower-confidence candidates visible to a reviewer. The first three groups had been inspected in earlier rounds. The final tile was reserved before freezing the safeguard and first scored afterwards.",
        "| Evaluation roofs | Roofs | False positives v15 | False positives v17.1 | Misses v15 | Misses v17.1 |\n|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in sets.items():
        b, a = [counts(s["totals"]["review"], stage) for stage in (BEFORE, AFTER)]
        pieces[-1] += (
            f"\n| {NAMES[name]} | {s['roofs']:,} | {b[0]:,} | {a[0]:,} | {b[1]:,} | {a[1]:,} |"
        )
    pieces[-1] += (
        f"\n| **All held out** | **{n:,}** | **{before[0]:,}** | **{after[0]:,}** | **{before[1]:,}** | **{after[1]:,}** |"
    )
    pieces += [
        "| Type | False positives v15 → v17.1 | Misses v15 → v17.1 | Measured length covered v15 → v17.1 |\n|---|---:|---:|---:|"
    ]
    for k in KINDS:

        def typed(field, kind=k):
            return [
                sum(s["totals"]["review"][kind][v][field] for s in sets.values())
                for v in (BEFORE, AFTER)
            ]

        fp, fn, m = map(typed, ("wrong", "missed", "coveredM"))
        pieces[-1] += (
            f"\n| {k.title()} | {fp[0]:,} → {fp[1]:,} | {fn[0]:,} → {fn[1]:,} | {m[0]:,.1f} → {m[1]:,.1f} m |"
        )
    pieces += [
        "## Operating points",
        "| Model | Review false positives | Review misses | Automatic false positives | Automatic misses |\n|---|---:|---:|---:|---:|",
    ]
    for s in FINAL_STAGES:
        r, a = total("review", s), total("automatic", s)
        pieces[-1] += f"\n| {s} | {r[0]:,} | {r[1]:,} | {a[0]:,} | {a[1]:,} |"
    pieces += [
        "v16 measured cross-sections and both ends. v17 added checks for a shared endpoint and a photographed continuation. The guarded review restores a competing line when the first two verifiers disagree about an existing removal. A newly removed line also needs evidence along the longer fold. v17.1 favours recall in review. v17 generated fewer confirmed false positives overall and missed the known Bern ridge.",
        "## What changed on individual roofs",
        "![Original, reference, previous and revised drawings](held-out-pairs.jpg)",
        "| Roof | Surveyed feature | Result | Length covered on this roof and feature type |\n|---|---|---|---:|",
    ]
    for row in sorted(examples, key=lambda r: (r["region"], r["kind"])):
        b, a = (row["coveredM"][s] for s in (BEFORE, AFTER))
        pieces[-1] += (
            f"\n| {row['region']} {row['id'].removeprefix('ID_')[:8]} | {row['kind'].capitalize()} | {row['status'].capitalize()} | {b:.2f} → {a:.2f} m |"
        )
    pieces += [
        "Both disputed Bern axes are visible in the revised review at each location. In Christchurch, two ridges 0.64 m apart share an end. The longer trace covers the same sampled roof length, but suppressing the shorter one loses a second one-to-one match.",
        "## Mooroolbark",
        "![Three addressed pairs on the source aerials](mooroolbark-pairs.jpg)",
        "All twelve pairs have original-image fingerprints. Six roofs with separate human edits were also replayed. Five of those six have partial annotations. The twelve flagged pairs have no human decisions.",
        "| Flagged address | Feature | Aerial assessment | Revised drawing |\n|---|---|---|---|",
    ]
    for r in local["roofs"]:
        state = r["states"][AFTER]
        pieces[-1] += (
            f"\n| [{r['address']}]({r['openDrawing']}) | {r['kind'].title()} | {r['note']} | {'Keep both for review' if state == 'both' else 'Keep ' + state} |"
        )
    labels = signed["totals"]["review"]
    pieces += [
        "| Human-marked local features | Marked | Matches v15 → v17.1 | False positives v15 → v17.1 |\n|---|---:|---:|---:|"
    ]
    for k in KINDS:
        a, b = labels[k][BEFORE], labels[k][AFTER]
        pieces[-1] += (
            f"\n| {k.title()} | {a['marked']} | {a['matched']} → {b['matched']} | {a['wrong']} → {b['wrong']} |"
        )
    controls = sum(s["surveyPairs"] for s in sets.values())
    damage = sum(s["surveyLost"] for s in sets.values())
    pieces += [
        "[Original comparison sheets for pairs 1–4](../fold-pairs-v16/review-pairs-01-04.jpg) · [Pairs 5–8](../fold-pairs-v16/review-pairs-05-08.jpg) · [Pairs 9–12](../fold-pairs-v16/review-pairs-09-12.jpg)",
        "## How the experiment was scored",
        "The twelve examples contributed physical gaps, angles and relative lengths. Those patterns were transferred to other roofs with survey or laser evidence. The endpoint model was fitted on 5,788 development roofs, then checked on a separate 1,724. The 12 visual assessments remain provisional. Held-out roof identities and geometric reference matches were checked against every earlier per-roof result.",
        f"A match requires the correct type, at most 10 degrees of angular difference, at most 0.5 m line separation and at least half of each line within the comparison band. Each reference and prediction can match once. Unmatched complete-survey predictions count as false positives. On partially labelled roofs, unmatched predictions with insufficient evidence stay unconfirmed ({before[2]:,} → {after[2]:,} in the review drawing). All {controls - damage} of {controls} separately surveyed adjacent-fold controls kept both measured axes.",
        "Bern uses 2021 aerial imagery and surveyed 3D roof faces from © swisstopo. Christchurch uses independent height measurements and image-supported reference axes. Its 2025 aerials were captured for Environment Canterbury by Aerial Surveys and distributed through the LINZ Data Service under CC BY 4.0. Mooroolbark uses human edits on the original local aerials. [swisstopo aerial imagery](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10) · [swisstopo 3D buildings](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta) · [LINZ Christchurch imagery](https://data.linz.govt.nz/layer/123118-christchurch-0075m-urban-aerial-photos-2025/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
        "The next training examples to label are the ten unresolved local pairs and measured ridges like Christchurch 2072311, where a shared endpoint can belong to two distinct ridges. The Bern and Christchurch cases in this report stay in evaluation.",
        "[Per-roof results](held-out-roofs.json.gz) · [Totals by region and model](held-out.json) · [Human-edit replay](human-edits.json) · [Flagged-pair decisions](flagged-results.json)",
    ]
    atomic_text(REPORT / "README.md", "\n\n".join(pieces) + "\n")


if __name__ == "__main__":
    main()
