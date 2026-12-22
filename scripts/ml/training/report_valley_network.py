"""Render the recorded valley drawings and report coverage separately from measured accuracy."""

import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import scene_roof_network as scenes
from .. import valley_span_agreement as spans
from ..valley_trace_examples import font
from .batch_valley_network import link
from .evaluate_roof_crests import read
from .fit_valley_network import REPORT
from .prepare_direct_valleys import digest


def title(text):
    street = text.split(" MOOROOLBARK")[0].split(",")[0].title().replace("Unit Unit ", "Unit ")
    return re.sub(r"^(Unit \S+) (?=\d)", r"\1, ", street)


def native(scene, obj, source):
    path = Path("data/scenes") / scene
    s = read(path / "latest.json")
    if s["image_sha256"] != source:
        raise ValueError("Example aerial changed")
    r = next(r for r in s["objects"] if r["id"] == obj)
    return scenes.read_source(path, s), np.array(r["ring"])


def line(draw, p, q, color, width, pattern=None):
    a, b = np.asarray(p), np.asarray(q)
    length = np.linalg.norm(b - a)
    if length < 0.01:
        return
    axis = (b - a) / length
    strokes = (
        [(0, length)]
        if pattern is None
        else [(s, min(s + pattern[0], length)) for s in np.arange(0, length, sum(pattern))]
    )
    for s, t in strokes:
        xy = [tuple(a + s * axis), tuple(a + t * axis)]
        draw.line(xy, fill="#27323a", width=width + 2)
        draw.line(xy, fill=color, width=width)


def gallery(signed, items):
    # The complete signed roof and two different examples from the ungraded batch.
    human = next(r for r in signed["roofs"] if r["complete"])
    examples = [
        (
            title(human["address"]),
            human["scene"],
            human["object"],
            human["source"],
            human["before"]["reviewCrests"]["lines"],
            human["after"]["reviewCrests"]["lines"],
            human["refs"],
        )
    ]
    by_address = sorted((r for r in items if r["status"] == "drawn"), key=lambda r: r["address"])
    for first in (True, False):
        for item in by_address:
            tier = item["review"]
            now = sum(r["kind"] == "valley" for r in tier["lines"])
            if now <= tier["previousValleys"] or (
                tier["previousValleys"] != 0 if first else now < 3
            ):
                continue
            if item["scene"] in {ex[1] for ex in examples}:
                continue
            originals = {r["id"]: r for r in tier["previousValleyAxes"]}
            old = [
                originals.get(r["id"], r)
                for r in tier["lines"]
                if r["source"] != "opticalValleyNet"
            ]
            examples.append(
                (
                    title(item["address"]),
                    item["scene"],
                    item["object"],
                    item["photo"],
                    old,
                    tier["lines"],
                    [],
                )
            )
            break
    w, h, pad, gap = 266, 190, 17, 10
    row_h = h + 34
    plate = Image.new(
        "RGB", (2 * pad + 3 * w + 2 * gap, 98 + len(examples) * row_h + 42), "#15221f"
    )
    d = ImageDraw.Draw(plate)
    d.text((pad, 10), "Mooroolbark roof valleys", font=font(25, True), fill="#f1f7f4")
    for j, name in enumerate(
        ("Original aerial", "Previous review · v12.1", "Current review · v13")
    ):
        d.text((pad + j * (w + gap), 53), name, font=font(16, True), fill="#e1efe8")
    for i, (address, scene, obj, photo, before, after, human_marks) in enumerate(examples):
        image, ring = native(scene, obj, photo)
        left = ring.min(axis=0)
        right = ring.max(axis=0)
        if human_marks:
            points = np.asarray(human_marks).reshape(-1, 2)
            padding = np.ptp(points, axis=0).max() * 0.35
            left, right = points.min(axis=0) - padding, points.max(axis=0) + padding
        scale = min((w - 16) / max(1, right[0] - left[0]), (h - 16) / max(1, right[1] - left[1]))
        origin = (left + right) / 2 - np.array([w, h]) / (2 * scale)
        y = 78 + i * row_h
        caption = f"{address} · marked valley detail" if human_marks else address
        d.text((pad, y), caption, font=font(15, True), fill="#f1f7f4")
        chip = image.transform(
            (w, h),
            Image.Transform.AFFINE,
            (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
            Image.Resampling.BILINEAR,
        )
        for j, rows in enumerate((None, before, after)):
            tile = chip.copy()
            ink = ImageDraw.Draw(tile)
            if rows is not None:
                for kind in ("ridge", "valley"):
                    for row in rows:
                        if row["kind"] == kind:
                            a, b = (np.asarray(row["points"]) - origin) * scale
                            line(
                                ink,
                                a,
                                b,
                                "#8ce3bd" if kind == "ridge" else "#eaacff",
                                2 if kind == "ridge" else 3,
                                None if kind == "ridge" else (6, 3),
                            )
                for p in human_marks:
                    a, b = (np.array(p) - origin) * scale
                    line(ink, a, b, "#fff0ac", 1, (2, 5))
            plate.paste(tile, (pad + j * (w + gap), y + 24))
    y = plate.height - 25
    for x, name, col, pat in (
        (pad, "Valley", "#eaacff", (6, 3)),
        (142, "Ridge", "#8ce3bd", None),
        (262, "Human valley mark · first roof", "#fff0ac", (2, 5)),
    ):
        line(d, [x, y], [x + 29, y], col, 3, pat)
        d.text((x + 38, y - 9), name, font=font(14), fill="#e1efe8")
    plate.save(REPORT / "valley-comparison.jpg", quality=94, subsampling=0)
    links = []
    for address, scene, obj, *_ in examples:
        history = Path("data/scenes") / scene / "review.json"
        saved = read(history)["objects"] if history.exists() else []
        replaced = any(r["id"] == obj and r["status"] == "superseded" for r in saved)
        links.append((address, link(scene, obj, status="superseded" if replaced else "all")))
    return links


def table_pair(row, key, decimals=0):
    return f"{row['before'][key]:,.{decimals}f} → {row['after'][key]:,.{decimals}f}"


def main():
    batch = read(REPORT / "mooroolbark.json")
    signed = read(REPORT / "human-edits.json")
    regions = read(REPORT / "held-out.json")
    cam = read(REPORT / "cambridge.json")
    optical = read(spans.optical.REGISTRATION)
    corner = read(REPORT / "corner-experiment.json")
    if corner["opticalRegistrationSha256"] != digest(spans.optical.REGISTRATION):
        raise ValueError("Corner comparison used a different optical model")
    trial = corner["validation"]
    corner_result = dict(
        zip(trial["fields"], trial["differences"][1][trial["cuts"].index(0.5)], strict=True)
    )
    archive = REPORT / "mooroolbark-drawings.json.gz"
    if digest(archive) != batch["drawingsSha256"] or any(
        r["registration"] != digest(spans.REGISTRATION) for r in (batch, signed, regions, cam)
    ):
        raise ValueError("Mixed checkpoints or incomplete batch")
    with gzip.open(archive, "rt") as f:
        rows = json.load(f)["items"]
    examples = gallery(signed, rows)
    report = [
        "# Valleys across Mooroolbark",
        "",
        f"The model ran on {batch['roofs']:,} address-linked roofs across {batch['scenes']} original aerials. Each selected address lies inside Mooroolbark, has one address pin and one complete aerial roof, and its mapped and aerial outlines overlap by at least 70%. These counts measure model coverage. Human fold accuracy is measured separately below.",
        "",
        "![Original imagery and the two model drawings](valley-comparison.jpg)",
        "",
        "Open the review drawings for "
        + ", ".join(f"[{n}]({url})" for n, url in examples)
        + ". The first roof has a completed human drawing. The other examples are model proposals.",
        "",
        "| Mooroolbark drawing | Roofs with valleys, v12.1 → v13 | Valleys drawn, v12.1 → v13 | Roofs getting their first valley |",
        "|---|---:|---:|---:|",
    ]
    for k, name in (("automatic", "Automatic"), ("review", "Including review suggestions")):
        v = batch[k]
        report.append(
            f"| {name} | {v['previousRoofs']:,} → {v['roofs']:,} | {v['previousLines']:,} → {v['lines']:,} | {v['firstValley']} |"
        )
    report.extend(
        [
            "",
            "Every address has its own scene link. The full drawings include the source image hash, saved footprint version, native pixel coordinates, and the earlier positions of any realigned valleys. [Address list](mooroolbark-addresses.csv) · [All drawings](mooroolbark-drawings.json.gz)",
            "",
            "## Accuracy against reference drawings",
            "",
            "A match requires a valley to lie within 0.5 m and 10° of the reference and cover at least half of both lines. Covered metres also credit partial matches. Each true stroke can match once. Five of the six signed Mooroolbark drawings are partial. For those roofs and laser-labelled roofs, predictions without enough evidence stay unconfirmed. Bern has complete surveys.",
            "",
            "| Test roofs | Drawing | Misses | Confirmed false positives | Unconfirmed | Marked metres covered | Correct eave tips |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    sets = [
        (f"{len(signed['roofs'])} signed Mooroolbark", signed["totals"]),
        ("27 Cambridge archived crop", cam),
    ]
    for record in regions["sets"].values():
        sets.append((f"{record['roofs']:,} Bern and Christchurch", record["totals"]))
    heldout = regions["sets"].values()
    totals = {
        tier: {
            stage: sum((Counter(r["totals"][tier][stage]) for r in heldout), Counter())
            for stage in ("before", "after")
        }
        for tier in ("automatic", "review")
    }
    sets.append((f"All {sum(r['roofs'] for r in heldout):,} held-out roofs", totals))
    for name, both in sets:
        for tier in ("automatic", "review"):
            r = both[tier]
            report.append(
                "| "
                + " | ".join(
                    [
                        name,
                        tier,
                        table_pair(r, "missed"),
                        table_pair(r, "wrong"),
                        table_pair(r, "unconfirmed"),
                        f"{table_pair(r, 'coveredM', 1)} / {r['before']['markedM']:,.1f}",
                        f"{table_pair(r, 'reachingCorrectEave')} / {r['before']['referenceTips']:,}",
                    ]
                )
                + " |"
            )
    human = next(r for r in signed["roofs"] if r["complete"])
    s = human["review"]
    report.extend(
        [
            "",
            f"The human edit at {title(human['address'])} records a {s['before']['markedM']:.2f} m valley. The previous review drawing follows {s['before']['coveredM']:.2f} m of the mark and the new drawing follows {s['after']['coveredM']:.2f} m. This signed roof exposed a short duplicate during development. The regional test roof IDs were excluded from fitting and threshold selection. The 27 Cambridge crop has a separate, partial, unchecked archived drawing. [Signed edits](human-edits.json) · [Cambridge archive](cambridge.json) · [Held-out geographic results](held-out.json)",
            "",
            f"The additional detector scores native roof seams using their direction, contrast, distance to roof edges and the valley signal from the existing neural network. Fitting used {optical['training']['roofs']:,} training roofs. Separate cutoffs on {optical['validation']['roofs']:,} validation roofs govern automatic lines and lower-confidence review suggestions. If a short seam follows an existing valley, the model checks for distinct roof surfaces before fitting one longer line along the better-supported axis. A plausible alternative can be held for review while the automatic drawing keeps the previous valley.",
            "",
            f"The corner-only experiment at its 0.50 cutoff added {corner_result['matched']:.0f} matches and {corner_result['wrong']:.0f} confirmed false positives to the validation review drawing. The released drawing uses the optical and paired-line methods. [Corner experiment](corner-experiment.json) · [Valley weights and thresholds](../../../scripts/ml/data/fold-model/direct-roof-valleys-v13.json) · [Paired-line validation](../../../scripts/ml/data/fold-model/roof-valley-span-v13.json)",
            "",
            "Run `task property:roof-network:batch-valleys` to redraw the matched addresses and reproduce the comparisons. The fitting and calibration command is `task property:roof-network:train-valley-network`.",
        ]
    )
    (REPORT / "README.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
