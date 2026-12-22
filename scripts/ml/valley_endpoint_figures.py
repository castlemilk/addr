"""Show identical aerial pixels and mark the tips of each compared valley segment."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def comparison(path, photo, roof, truth, before, after, title, label, caption, *, zoom=False):
    points = np.concatenate(
        [np.array(p) for p in truth] + [np.array(r["points"]) for r in before + after]
    )
    if zoom:
        lo = points.min(axis=0) - 17
        hi = points.max(axis=0) + 17
    else:
        lo = np.array(roof.bounds[:2]) - 7
        hi = np.array(roof.bounds[2:]) + 7
    lo = np.maximum(0, np.floor(lo).astype(int))
    hi = np.minimum(photo.size, np.ceil(hi).astype(int))
    size = hi - lo
    scale = min(355 / size[0], 354 / size[1])
    w, h = np.rint(size * scale).astype(int)
    chip = photo.crop((*lo, *hi)).resize((w * 2, h * 2), Image.Resampling.BICUBIC)
    margin = 16
    page = Image.new("RGB", ((w + margin) * 3 + margin, h + 127), "#142627")
    draw = ImageDraw.Draw(page)

    def font(px):
        return ImageFont.load_default(size=px)

    draw.text((margin, 10), title, font=font(24), fill="#f3f5ec")
    colors = ["#c8ffd6", "#ffad6f", "#63f2eb"]

    def frame(p):
        return (np.array(p) - lo + 0.5) * np.array([w, h]) * 2 / size

    for i, (heading, lines) in enumerate(
        [
            (label, truth),
            ("Previous model", [r["points"] for r in before]),
            ("Updated model", [r["points"] for r in after]),
        ]
    ):
        x = margin + i * (w + margin)
        draw.text((x, 46), heading, font=font(18), fill=colors[i])
        pane = chip.copy()
        ink = ImageDraw.Draw(pane)
        for ring in (roof.exterior, *roof.interiors):
            ink.line([tuple(p) for p in frame(ring.coords)], fill="#ecead7", width=2)
        for line in lines:
            a, b = frame(line)
            ink.line([tuple(a), tuple(b)], fill="#253534", width=7)
            ink.line([tuple(a), tuple(b)], fill=colors[i], width=4)
            for tip in (a, b):
                tx, ty = tip
                ink.ellipse(
                    (tx - 5, ty - 5, tx + 5, ty + 5), fill=colors[i], outline="#203635", width=2
                )
        page.paste(pane.resize((w, h), Image.Resampling.LANCZOS), (x, 73))
    draw.text((margin, h + 88), caption, font=font(15), fill="#e3e9e0")
    page.save(path)


def christchurch():
    """Compare both shortlists with every individual laser segment that the junction release dropped."""
    from . import valley_check_selection, valley_endpoints
    from .evaluate_fold_retrace import read
    from .evaluate_valley_endpoints import OUT
    from .experiments.roof_benchmark.reviews import line_match_pairs
    from .scene_training import atomic_json
    from .training import heldout_linz_branches as linz
    from .training.valley_endpoint_cases import WORK, nz_sets

    changes = [
        r for r in read(OUT / "christchurch-regressions.json") if r["preceding"] and not r["before"]
    ]
    cases = []
    diagnoses = []
    for (area, group), job in nz_sets().items():
        if group not in ("original", "additional") or job[1] != "test":
            continue
        selected = {int(r["building"]) for r in changes if int(r["building"]) in job[2]}
        if not selected:
            continue
        saved = read(WORK / (area + "-" + group + ".json"))["roofs"]
        for image, roof, gsd, *_, refs, info in linz.reference_roofs(
            (area, "test", set(selected), job[3])
        ):
            ident = info["building"]
            entry = saved[str(ident)]
            trace = entry["trace"]
            after = valley_endpoints.refine(trace, image, roof, gsd)
            queue = valley_check_selection.select(
                entry["shortlist"], entry["previousSurvey"], trace, image, roof, gsd, trace["lines"]
            )
            corrected = valley_endpoints.apply_to_checks(queue, after, gsd)
            initial = entry["shortlist"]
            survey = entry["previousSurvey"]
            rows = valley_check_selection.entries(initial, survey, trace, trace["lines"], gsd)
            options = valley_check_selection.options(rows, initial, survey, trace, gsd)
            available = set(index for pair in options for index in pair)
            for rec in (r for r in changes if int(r["building"]) == ident):
                reference = refs[rec["mark"] - 1]
                target = np.asarray(reference) / gsd
                matching = [
                    i
                    for i, r in enumerate(rows)
                    if line_match_pairs([reference], [(np.array(r["points"]) * gsd).tolist()])
                ]
                if rec["after"]:
                    decision = "Recovered"
                elif not matching:
                    decision = "No measured candidate matches"
                elif not available.intersection(matching):
                    decision = "Conflicts with a protected check or overlaps the other slot"
                else:
                    decision = "An eligible matching line was outranked at the two-check budget"
                cases.append((ident, rec, roof, image, target, initial, corrected))
                diagnoses.append(
                    dict(
                        **rec,
                        decision=decision,
                        referenceSourcePixels=target.round(3).tolist(),
                        matchingCandidateIds=[rows[i]["id"] for i in matching],
                        eligibleMatchingCandidateIds=[
                            rows[i]["id"] for i in matching if i in available
                        ],
                        oldQueue=initial,
                        newQueue=corrected,
                    )
                )
    atomic_json(OUT / "christchurch-branch-recheck.json", diagnoses)

    tile = 147
    row_h = tile + 49
    col_w = 3 * tile + 21
    document = Image.new("RGB", (col_w * 2 + 16, 80 + row_h * ((len(cases) + 1) // 2)), "#132425")
    ink = ImageDraw.Draw(document)
    ink.text(
        (14, 9), "Christchurch valley recheck", fill="white", font=ImageFont.load_default(size=23)
    )
    ink.text(
        (14, 42),
        "Each group shows the laser reference, previous two checks and updated two checks.",
        fill="#d8e5e1",
        font=ImageFont.load_default(size=16),
    )
    for i, (ident, r, roof, im, target, before, after) in enumerate(
        sorted(cases, key=lambda x: x[0])
    ):
        x = 13 + i % 2 * col_w
        y = 79 + i // 2 * row_h
        color = "#aaf2ce" if r["after"] else "#ffc781"
        ink.text(
            (x, y),
            f"{ident}  ·  branch {r['mark']}  ·  "
            + ("recovered" if r["after"] else "still missed"),
            fill=color,
            font=ImageFont.load_default(size=15),
        )
        lo = np.floor(roof.bounds[:2]).astype(int) - 4
        hi = np.ceil(roof.bounds[2:]).astype(int) + 4
        side = max(hi - lo)
        lo = (lo + hi - side) // 2
        crop = im.crop((*lo, *(lo + side))).resize((tile, tile), Image.Resampling.BICUBIC)
        for j, (name, lines, shade) in enumerate(
            (
                ("Laser", [target], "#a9ffc7"),
                ("Before", [row["points"] for row in before], "#ffac62"),
                ("After", [row["points"] for row in after], "#64f9ef"),
            )
        ):
            chip = crop.copy()
            pen = ImageDraw.Draw(chip)
            for line in lines:
                a, b = (np.asarray(line) - lo + 0.5) * tile / side
                pen.line([tuple(a), tuple(b)], fill="#263734", width=4)
                pen.line([tuple(a), tuple(b)], fill=shade, width=2)
            tx = x + j * tile
            document.paste(chip, (tx, y + 22))
            ink.text((tx, y + 25 + tile), name, font=ImageFont.load_default(size=13), fill=shade)
    if len(cases) != len(changes):
        raise ValueError("Missing historical branch on contact sheet")
    document.save(OUT / "christchurch-recheck.jpg", quality=91)
