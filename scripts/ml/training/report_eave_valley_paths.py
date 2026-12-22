"""Show every above-threshold proposal from the independent Aarau panel."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString

from ..experiments.roof_benchmark.reviews import line_match_pairs
from .audit_raised_valleys import REPORT, WORK, profile
from .fit_eave_valley_paths import CONFIRM, OUT
from .score_drainage_seams import FRESH, inputs, refs, summary
from .small_eave_returns import digest, read, write


def evidence():
    s = CONFIRM
    folder = WORK / s
    seal = read(OUT / (s + "-seal.json"))
    source = folder / "missing-path-predictions.json"
    assert seal["predictions"] == digest(source)
    reviews = read(source)
    truth = refs(s)
    official = read(REPORT / "sources.json")
    tile = next(t for t, entry in official.items() if entry["split"] == s)
    from pathlib import Path

    faces = dict(read(Path(official[tile]["folder"]) / (tile + ".roofs.json")))
    result = []
    for row in inputs(s):
        uid, g = row["id"], row["g"]
        item = reviews[uid]
        if not item["review"]:
            continue
        answer = truth[uid]
        target = (np.asarray(answer["valleys"]) * g).tolist()
        drawn = [(np.asarray(p) * 2 * g).tolist() for p in item["baseline"] + item["review"]]
        pairs = {j: i for i, j in line_match_pairs(target, drawn)}
        tri = np.asarray(faces[uid])
        start = np.asarray(answer["ring"]).min(axis=0) * g
        origin = [tri[:, :, 0].min(), tri[:, :, 1].max()]
        for j, proposal in enumerate(item["review"]):
            metres = np.asarray(proposal) * 2 * g
            measured = profile((metres - start) * [1, -1] + origin, tri)
            result.append(
                dict(
                    id=uid,
                    points=proposal,
                    surveyMatch=pairs.get(j + len(item["baseline"])),
                    drawnM=LineString(metres).length,
                    **measured,
                )
            )
    write(OUT / "aarau-reviewed-paths.json", result)
    return result, truth


def pictures(result, truth):
    w, h, pad = 258, 233, 14
    canvas = Image.new("RGB", (3 * (w + pad) + pad, 86 + len(result) * (h + 34) + 22), "#f4f3ec")
    draw = ImageDraw.Draw(canvas)
    text = ImageFont.load_default(size=16)
    draw.text(
        (pad, 10),
        "Aarau  |  Both missing-valley suggestions",
        font=ImageFont.load_default(size=24),
        fill="#172f35",
    )
    for i, label in enumerate(("Original aerial", "Suggested valley", "Surveyed valleys")):
        draw.text((pad + i * (w + pad), 51), label, font=text, fill="#172f35")
    for i, q in enumerate(result):
        uid = q["id"]
        a = truth[uid]
        r = np.asarray(a["ring"])
        photo = Image.open(WORK / CONFIRM / (uid + ".png")).convert("RGB")
        lo = np.maximum(0, np.floor(r.min(axis=0) - 8).astype(int))
        hi = np.minimum(photo.size, np.ceil(r.max(axis=0) + 8).astype(int))
        crop = photo.crop((*lo, *hi))
        scale = min(w / crop.width, h / crop.height)
        dims = (round(crop.width * scale), round(crop.height * scale))
        y = 76 + i * (h + 34)
        for c, lines in enumerate(([], [np.asarray(q["points"]) * 2], a["valleys"])):
            im = crop.resize(dims, Image.Resampling.BICUBIC)
            context = ImageDraw.Draw(im)
            for p in lines:
                pts = [tuple(v) for v in (np.asarray(p) - lo) * (np.asarray(dims) / crop.size)]
                colour = "#ffb650" if c == 1 else "#8cf6ea"
                context.line(pts, fill="#172f35", width=5)
                context.line(pts, fill=colour, width=2)
                for x, py in pts:
                    context.ellipse(
                        (x - 2.5, py - 2.5, x + 2.5, py + 2.5), fill=colour, outline="#172f35"
                    )
            x = pad + c * (w + pad)
            canvas.paste(im, (x + (w - dims[0]) // 2, y + (h - dims[1]) // 2))
            label = (
                uid[3:11]
                if c == 0
                else ("Matches survey" if q["surveyMatch"] is not None else "False suggestion")
                if c == 1
                else f"{len(lines)} surveyed valleys"
            )
            draw.text((x, y + h + 3), label, font=text, fill="#172f35")
    draw.text(
        (pad, canvas.height - 24),
        "Aerial and roof survey © swisstopo. The automatic drawing had no valleys on either roof.",
        font=ImageFont.load_default(size=14),
        fill="#36565b",
    )
    canvas.save(OUT / "aarau-comparison.jpg", quality=93)


def totals():
    panels = {}
    for label, sets in (
        ("Thun replay", ("replay84",)),
        ("Four earlier towns", (*FRESH, "winterthur")),
        ("Independent Aarau", (CONFIRM,)),
    ):
        rows = [r for s in sets for r in read(OUT / (s + "-scores.json"))]
        panels[label] = dict(
            roofs=len(rows),
            reviewCount=sum(r["reviewCount"] for r in rows),
            additionalWithCandidate=sum(r["newAvailable"] for r in rows),
            **{
                k: summary([r[k] for r in rows])
                for k in ("baseline", "withReview", "limitedReview")
            },
        )
    write(OUT / "comparison.json", panels)


if __name__ == "__main__":
    proposals, answers = evidence()
    pictures(proposals, answers)
    totals()
