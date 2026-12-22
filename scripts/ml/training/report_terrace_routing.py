"""Render the actual three-level drawing and trace the 28-roof errors back to inference."""

from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import roof_end_surfaces, roof_terrace_steps
from ..roof_terrace_evidence import RoofImage
from ..roof_terrace_weights import registered
from . import terrace_samples as data
from .evaluate_terrace_routing import inputs
from .small_eave_returns import read, shell, write
from .terrace_step_reference import aligned_labels, surveyed_steps
from .valley_span_metrics import measure


def font(size, bold=False):
    options = [
        Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if bold else "Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu")
        / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ]
    for p in options:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size=size)


def panel_points(path, origin, scale, offset):
    return [tuple(p) for p in ((np.asarray(path) - origin) * scale + offset).round().astype(int)]


def visual(folder, row, ans):
    uid, g = row["id"], row["g"]
    photo, _ = data.bank.aerial.photographs(folder, row)
    old = read(data.WORK / "baseline" / (uid + ".json"))
    new = read(data.WORK / "drawings" / (uid + ".json"))
    tri = np.array(ans["mesh"])
    gold = surveyed_steps(tri, ans["pixelOrigin"], g)
    measured = measure(
        (gold * g).tolist(), [(np.array(q["points"]) * g).tolist() for q in new["terraceSteps"]]
    )
    lo = np.floor(np.asarray(shell(row).bounds[:2]) - 13).astype(int)
    hi = np.ceil(np.asarray(shell(row).bounds[2:]) + 13).astype(int)
    frame = photo.crop((*lo, *hi))
    w, h = 330, 347
    scale = min(w / frame.width, h / frame.height)
    frame = frame.resize(
        (round(frame.width * scale), round(frame.height * scale)), Image.Resampling.LANCZOS
    )
    size = (w, h)
    offset = np.array([(w - frame.width) // 2, (h - frame.height) // 2])

    points = partial(panel_points, origin=lo, scale=scale, offset=offset)

    panels = []
    for n in range(4):
        panel = Image.new("RGB", size, "#1f2d2a")
        panel.paste(frame, tuple(offset))
        overlay = Image.new("RGBA", size)
        draw = ImageDraw.Draw(overlay)
        if n == 3:
            bands = np.unique(tri[:, :, 2].round(1))
            colors = ["#305D7388", "#9FD8B4AA", "#F4A65DBB"]
            for t in tri:
                z = np.median(t[:, 2])
                xy = t[:, :2] * [1 / g, -1 / g] + ans["pixelOrigin"]
                draw.polygon(points(xy), fill=colors[np.abs(bands - z).argmin()])
        if n:
            draw.line(points(row["ring"]), fill="#d9eee3", width=2, joint="curve")
        if n == 1:
            for q in old["lines"]:
                draw.line(points(q["points"]), fill="#792c22", width=4)
                draw.line(points(q["points"]), fill="#ff9f8d", width=2)
        if n == 2:
            for q in new["terraceSteps"]:
                draw.line(points(q["points"]), fill="#443821", width=6)
                draw.line(points(q["points"]), fill="#ffcf63", width=3)
        if n == 3:
            for i, p in enumerate(gold):
                missing = i not in measured["matches"]
                draw.line(points(p), fill="#362b2e", width=6)
                draw.line(points(p), fill="#ff9bcc" if missing else "#ffe59e", width=3)
                if missing:
                    x, y = np.mean(points(p), axis=0).astype(int)
                    draw.ellipse((x - 12, y - 19, x + 12, y + 19), outline="#ff9bcc", width=2)
        panels.append(Image.alpha_composite(panel.convert("RGBA"), overlay).convert("RGB"))
    canvas = Image.new("RGB", (1420, 498), "#f7f6ef")
    text = ImageDraw.Draw(canvas)
    text.text(
        (24, 14), "Three roof levels on the same footprint", font=font(27, True), fill="#163631"
    )
    titles = ["Original aerial", "Previous model", "Revised model", "Independent height survey"]
    missing = [
        np.linalg.norm(np.subtract(*p)) * g
        for i, p in enumerate(gold)
        if i not in measured["matches"]
    ]
    survey_note = (
        f"Pink marks the missed {missing[0]:.2f} m step"
        if len(missing) == 1
        else f"{len(missing)} surveyed boundaries missed"
    )
    notes = [
        "swisstopo aerial",
        f"{len(old['lines'])} pitched folds",
        f"{len(new['terraceSteps'])} terrace boundaries drawn",
        survey_note,
    ]
    for i, panel in enumerate(panels):
        x = 24 + i * 348
        text.text((x, 58), titles[i], font=font(19, True), fill="#163631")
        canvas.paste(panel, (x, 87))
        text.text((x, 446), notes[i], font=font(15), fill="#253f39")
    text.text(
        (24, 477),
        "Surveyed heights range from 698.9 to 701.9 m. The model used the aerials and eave outline.",
        font=font(13),
        fill="#526661",
    )
    canvas.save(data.OUT / "three-terrace-comparison.jpg", quality=94, subsampling=0)


def pitched_examples():
    from .prepare_roof_crests import surveyed_crests

    examples = {
        "ID_833F68FC-EEEE-4B8E-9C31-7A2FBE1A582A": (0, "ridge"),
        "ID_06C86B7B-29CE-4C3C-A5A4-AC983B88042D": (1, "hip"),
    }
    canvas = Image.new("RGB", (942, 708), "#f7f6ef")
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 12), "Two pitched roofs from the first 68", font=font(25, True), fill="#163631")
    for col, label in enumerate(("Original aerial", "Previous model", "Revised model")):
        draw.text((22 + col * 308, 52), label, font=font(18, True), fill="#163631")
    for split, folder, row in inputs():
        uid, g = row["id"], row["g"]
        if split != "fresh" or uid not in examples:
            continue
        n, kind = examples[uid]
        roof = shell(row)
        ans = read(folder / "answers.json")[uid]
        true = (
            np.array(surveyed_crests(np.array(ans["mesh"]))[kind]).reshape(-1, 2, 2)
            * [1 / g, -1 / g]
            + ans["pixelOrigin"]
        )
        photo, _ = data.bank.aerial.photographs(folder, row)
        graphs = [
            None,
            read(data.WORK / "baseline" / (uid + ".json")),
            read(data.WORK / "drawings" / (uid + ".json")),
        ]
        lo = np.maximum(np.floor(np.array(roof.bounds[:2]) - 8).astype(int), 0)
        hi = np.minimum(np.ceil(np.array(roof.bounds[2:]) + 8).astype(int), photo.size)
        crop = photo.crop((*lo, *hi))
        scale = min(286 / crop.width, 252 / crop.height)
        crop = crop.resize(
            (round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS
        )
        prior_matches = set()
        for col, graph in enumerate(graphs):
            panel = Image.new("RGB", (286, 252), "#23312e")
            off = np.array([(panel.width - crop.width) // 2, (panel.height - crop.height) // 2])
            panel.paste(crop, tuple(off))
            pen = ImageDraw.Draw(panel)

            pts = partial(panel_points, origin=lo, scale=scale, offset=off)

            pen.line(pts(row["ring"]), fill="#e4eadd", width=1)
            if graph is not None:
                paths = [q["points"] for q in graph["lines"] if q["kind"] == kind]
                for path in paths:
                    pen.line(pts(path), fill="#12332e", width=5)
                    pen.line(pts(path), fill="#73ebd5", width=3)
                result = measure((true * g).tolist(), [(np.array(p) * g).tolist() for p in paths])
                if col == 1:
                    prior_matches = set(result["matches"])
                if col == 2:
                    for i, ref in enumerate(true):
                        if i in prior_matches and i not in result["matches"]:
                            for t in np.arange(0, 0.99, 0.18):
                                p = np.array(
                                    [ref[0] + s * (ref[1] - ref[0]) for s in (t, min(t + 0.09, 1))]
                                )
                                pen.line(pts(p), fill="#ff9bcc", width=3)
            canvas.paste(panel, (22 + col * 308, 82 + n * 308))
        caption = (
            "Both drawings cover the full 12.17 m ridge."
            if n == 0
            else "Pink shows the 5.14 m surveyed hip that the revised model missed."
        )
        draw.text((22, 343 + n * 308), caption, font=font(16), fill="#253f39")
    draw.text(
        (22, 682),
        "Each row displays only the fold type being compared. Original aerials and 3D reference from swisstopo.",
        font=font(13),
        fill="#526661",
    )
    canvas.save(data.OUT / "pitched-examples.jpg", quality=93, subsampling=0)


def report():
    comparison = read(data.OUT / "comparison.json")
    card, weights = registered()
    if comparison["releaseSha256"] != card["releaseSha256"]:
        raise ValueError("Report and model are from different releases")
    index = {r["roof"]: r for r in comparison["rows"]}
    counts = Counter()
    for split, folder, row in inputs():
        uid, g = row["id"], row["g"]
        if split != "previous" or index[uid]["surveyFamily"] != "low":
            continue
        ans = read(folder / "answers.json")[uid]
        gold = surveyed_steps(np.array(ans["mesh"]), ans["pixelOrigin"], g)
        if uid == comparison["target"]["roof"]:
            visual(folder, row, ans)
        if index[uid]["route"] != "low-slope":
            counts["terraceExpertNotSelected"] += len(gold)
            continue
        roof = shell(row)
        im, others = data.bank.aerial.photographs(folder, row)
        readers = [RoofImage(p, roof, g) for p in [im, *others]]
        paths, _, _ = roof_terrace_steps.measurements(readers, roof, g, weights)
        proposals = [*paths, *[p[[0, 3]] for p in roof_end_surfaces.projections(roof, g)]]
        graph = read(data.WORK / "drawings" / (uid + ".json"))
        accepted = [(np.array(q["points"]) * g).tolist() for q in graph["terraceSteps"]]
        matched = set(measure((gold * g).tolist(), accepted)["matches"])
        for i, p in enumerate(gold):
            if i in matched:
                counts["drawn"] += 1
            elif aligned_labels(proposals, [p], g).any():
                counts["candidateWithheldOrDidNotClose"] += 1
            else:
                counts["noMatchingCandidate"] += 1
    if sum(counts.values()) != comparison["groups"]["previous-low"]["after"]["step"]["marked"]:
        raise ValueError("Unaccounted surveyed steps")
    write(
        data.OUT / "step-errors.json",
        dict(releaseSha256=card["releaseSha256"], original28=dict(counts)),
    )
    pitched_examples()
    print(counts)


if __name__ == "__main__":
    report()
