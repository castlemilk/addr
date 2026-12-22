"""Report the two sealed ranking policies and show their suggestions beside the original survey."""

from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString

from .. import valley_path_ranking as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .audit_raised_valleys import WORK, profile
from .bench_valley_path_ranking import EXTRA, FRESH, OUT, REPLAY, components, triangles
from .score_drainage_seams import refs
from .small_eave_returns import digest, read, write


def aggregate(sets):
    results = [read(OUT / (s + "-summary.json")) for s in sets]
    first = results[0]
    return {
        "roofs": sum(t["roofs"] for t in results),
        **{k: {v: sum(t[k][v] for t in results) for v in first[k]} for k in first if k != "roofs"},
    }


def inspect(split):
    planned = EXTRA / (split + "-frozen.json")
    assert digest(planned) == read(OUT / (split + "-seal.json"))["choices"]
    choices = read(planned)
    scores = components(split)
    truths = refs(split)
    summary = Counter()
    cases = {}
    for uid, d in scores.items():
        a = truths[uid]
        g = d["g"]
        base = [(np.asarray(p) * 2 * g).tolist() for p in d["baseline"]]
        candidate = [(np.array(p["points"]) * 2 * g).tolist() for p in d["options"]]
        truth = (np.asarray(a["valleys"]) * g).tolist()
        baseline_pairs = line_match_pairs(truth, base)
        pool_pairs = line_match_pairs(truth, base + candidate)
        summary.update(
            {
                "paths": len(candidate),
                "missingWithCandidate": len(pool_pairs) - len(baseline_pairs),
                "missingWithoutCandidate": len(truth) - len(pool_pairs),
            }
        )
        results = {}
        measured = {}
        for mode, idx in choices[uid].items():
            picks = [candidate[j] for j in idx]
            paired = {j: i for i, j in line_match_pairs(truth, base + picks)}
            for j in idx:
                if j not in measured:
                    native = 2 * np.asarray(d["options"][j]["points"])
                    line = (native - a["pixelOrigin"]) * [g, -g]
                    measured[j] = profile(line, np.asarray(triangles(d["tile"])[uid]))
            results[mode] = [
                dict(
                    points=d["options"][j]["points"],
                    path=j,
                    surveyedValley=paired.get(len(base) + k),
                    heightCheck=measured[j],
                )
                for k, j in enumerate(idx)
            ]
        if any(results.values()):
            cases[uid] = results
    return dict(**summary, suggested=cases)


def illustration(panels, short):
    aarau = "ID_1223AB8D-E89C-4766-B279-637549CF9A68"
    examples = [("aarau", aarau, "Live")]
    for s in FRESH:
        rows = read(OUT / (s + "-scores.json"))
        choices = panels[s]["suggested"]
        changes = [
            r
            for r in rows
            if r["id"] in choices
            and choices[r["id"]]["beforeFixed"] != choices[r["id"]]["afterFixed"]
        ]
        # Show the biggest gain in each town; when there is no gain, include
        # a changed proposal so misses and false suggestions remain visible.
        if not changes:
            changes = [r for r in rows if r["id"] in choices]
        best = max(
            changes,
            key=lambda r: (
                r["afterFixed"]["matched"] - r["beforeFixed"]["matched"],
                r["afterFixed"]["coveredM"] - r["beforeFixed"]["coveredM"],
                len(choices[r["id"]]["afterFixed"]),
            ),
        )
        examples.append((s, best["id"], "Fixed"))
    stubs = {(r["town"], r["id"]): r for r in short}
    for town, uid in stubs:
        if (town, uid, "Fixed") not in examples:
            examples.append((town, uid, "Fixed"))
    w, h, gap = 238, 185, 12
    canvas = Image.new("RGB", (4 * (w + gap) + gap, 88 + len(examples) * (h + 49) + 27), "#f6f4ed")
    pen = ImageDraw.Draw(canvas)

    def put(x, y, t, size, fill="#203a3d"):
        pen.text((x, y), t, font=ImageFont.load_default(size=size), fill=fill)

    put(gap, 8, "Missing valley suggestions against the roof survey", 24)
    put(
        gap,
        39,
        "Blue = automatic drawing     Amber = requested review     Green = surveyed valley",
        14,
    )
    for j, t in enumerate(
        ["Original aerial", "Earlier selection", "New selection", "Independent roof survey"]
    ):
        put(gap + j * (gap + w), 65, t, 16)
    captions = []
    for i, (s, uid, kind) in enumerate(examples):
        d = components(s)[uid]
        a = refs(s)[uid]
        options = panels[s]["suggested"].get(uid, {})
        p = Image.open(WORK / s / (uid + ".png")).convert("RGB")
        ring = np.asarray(a["ring"])
        lo = np.maximum(0, np.floor(ring.min(0) - 6).astype(int))
        hi = np.minimum(p.size, np.ceil(ring.max(0) + 6).astype(int))
        crop = p.crop((*lo, *hi))
        ratio = min(w / crop.width, h / crop.height)
        dim = np.maximum(1, np.rint(np.asarray(crop.size) * ratio).astype(int))
        start = 88 + (h + 49) * i
        town = {"aarau": "Aarau", "luzern": "Lucerne", "schaffhausen": "Schaffhausen"}[s]
        put(
            gap,
            start,
            f"{town}  ·  {uid[3:11]}  ·  "
            + ("individual review" if kind == "Live" else "five-check batch"),
            15,
        )
        notes = {}
        for j, key in enumerate((None, "before" + kind, "after" + kind, "survey")):
            im = crop.resize(tuple(dim), Image.Resampling.BICUBIC)
            overlay = ImageDraw.Draw(im)

            def stroke(points, colour, width, lo=lo, dim=dim, crop=crop, overlay=overlay):
                q = [tuple(v) for v in (np.asarray(points) - lo) * dim / crop.size]
                overlay.line(q, fill="#263d44", width=width + 2)
                overlay.line(q, fill=colour, width=width)

            if j in (1, 2):
                for line in d["baseline"]:
                    stroke(np.asarray(line) * 2, "#75cbee", 2)
                picks = options.get(key, [])
                for line in picks:
                    stroke(np.asarray(line["points"]) * 2, "#ffc354", 3)
                n = len(picks)
                matches = sum(q["surveyedValley"] is not None for q in picks)
                label = "No suggestion" if not n else f"{matches} of {n} suggestions confirmed"
                if key == "afterFixed" and (s, uid) in stubs:
                    stub = stubs[s, uid]
                    label = f"{stub['drawnM']:.2f} of {stub['markedM']:.2f} m drawn"
                notes[key] = label
            elif j == 3:
                for line in a["valleys"]:
                    stroke(line, "#70edbb", 3)
                n = len(a["valleys"])
                label = f"{n} surveyed " + ("valley" if n == 1 else "valleys")
            else:
                label = ""
            x = gap + j * (w + gap)
            canvas.paste(im, (x + (w - int(dim[0])) // 2, start + 21 + (h - int(dim[1])) // 2))
            put(x, start + 22 + h, label, 13)
        captions.append(dict(town=s, id=uid, mode=kind, **notes))
    put(gap, canvas.height - 23, "Imagery and surveyed roof geometry © swisstopo.", 12)
    canvas.save(OUT / "roof-comparison.jpg", quality=93)
    return captions


def report():
    panels = {s: inspect(s) for s in (*FRESH, "aarau")}
    write(OUT / "candidate-availability.json", panels)
    short = []
    for town in FRESH:
        truth = refs(town)
        inputs = components(town)
        for uid, choices in panels[town]["suggested"].items():
            for p in choices["afterFixed"]:
                refs_here = truth[uid]["valleys"]
                if (
                    p["surveyedValley"] is not None
                    or p["heightCheck"]["type"] != "draining planes"
                    or len(refs_here) != 1
                ):
                    continue
                g = inputs[uid]["g"]
                a = np.asarray(p["points"]) * 2 * g
                b = np.asarray(refs_here[0]) * g
                drawn = LineString(a)
                survey = LineString(b)
                share = (
                    survey.intersection(drawn.buffer(0.5, cap_style="flat")).length / survey.length
                )
                if drawn.length < survey.length and share < 0.5:
                    short.append(
                        dict(
                            town=town,
                            id=uid,
                            drawnM=drawn.length,
                            markedM=survey.length,
                            markedShare=share,
                            nearestEndpointM=np.linalg.norm(b[:, None] - a, axis=2)
                            .min(axis=1)
                            .tolist(),
                            heightCheck=p["heightCheck"],
                            drawnScenePixels=p["points"],
                            surveyNativePixels=refs_here[0],
                        )
                    )
    write(OUT / "short-valleys.json", short)
    fresh = aggregate(FRESH)
    old, new = fresh["beforeFixed"], fresh["afterFixed"]
    towns = {s: aggregate([s]) for s in FRESH}
    fresh_rows = [row for town in FRESH for row in read(OUT / (town + "-scores.json"))]
    by_shape = {}
    for shape in sorted({r["surveyGroup"] for r in fresh_rows}):
        subset = [r for r in fresh_rows if r["surveyGroup"] == shape]
        by_shape[shape] = {
            "roofs": len(subset),
            **{
                mode: {key: sum(r[mode][key] for r in subset) for key in subset[0][mode]}
                for mode in ("automatic", "beforeFixed", "afterFixed", "beforeLive", "afterLive")
            },
        }
    batch = (
        new["matched"] > old["matched"]
        and new["coveredM"] >= old["coveredM"]
        and all(
            q["afterFixed"]["missed"] <= q["beforeFixed"]["missed"]
            and q["afterFixed"]["false"] <= q["beforeFixed"]["false"]
            for q in towns.values()
        )
    )
    live = (
        batch
        and fresh["afterLive"]["missed"] <= fresh["beforeLive"]["missed"]
        and fresh["afterLive"]["false"] <= fresh["beforeLive"]["false"]
    )
    consensus = fresh["agreementLive"]
    agreement = (
        consensus["matched"] > fresh["automatic"]["matched"]
        and consensus["false"] < fresh["beforeLive"]["false"]
        and consensus["coveredM"] + 0.01 >= fresh["beforeLive"]["coveredM"]
        and all(q["agreementLive"]["missed"] <= q["beforeLive"]["missed"] for q in towns.values())
    )
    write(
        OUT / "comparison.json",
        dict(
            weights=read(model.CARD)["weights"],
            fresh=fresh,
            towns=towns,
            freshByRoofType=by_shape,
            historical=aggregate(REPLAY),
            replay84=aggregate(["replay84"]),
            aarau=aggregate(["aarau"]),
            decision=dict(
                batch=bool(batch), individualReview=bool(live), agreementFilter=bool(agreement)
            ),
            pictured=illustration(panels, short),
        ),
    )


if __name__ == "__main__":
    report()
