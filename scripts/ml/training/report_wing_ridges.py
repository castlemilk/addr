"""Publish independent ridge confirmation with an example of both a gain and an error."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import confirm_wing_ridges as run
from . import queue_wing_reviews as queue
from .prepare_parallel_folds import saved

OUT = run.OUT
V = (run.BEFORE, run.AFTER)


def drawing_examples(rows):
    blocks = run.draws()
    changed = [r for r in rows if r["v33.1"]["ridge"]["drawn"] > r["v32.1"]["ridge"]["drawn"]]
    best = max(
        (r for r in changed if r["v33.1"]["ridge"]["matched"] > r["v32.1"]["ridge"]["matched"]),
        key=lambda r: r["v33.1"]["ridge"]["coveredM"] - r["v32.1"]["ridge"]["coveredM"],
        default=None,
    )
    extra = next(
        (
            r
            for r in changed
            if r["v33.1"]["ridge"]["contradicted"] > r["v32.1"]["ridge"]["contradicted"]
        ),
        None,
    )
    chosen = [(r, label) for r, label in ((best, "Recovered ridge"), (extra, "Extra ridge")) if r]
    if not chosen:
        return []
    source = run.trial.old.read(run.MANIFEST)
    W, H = 290, 235
    sheet = Image.new("RGB", (3 * W, 52 + len(chosen) * (H + 34)), "#f7f6f1")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
    pen.text((10, 5), "Independent Bern-area survey", font=bold, fill="#153329")
    for j, h in enumerate(
        ("Earlier automatic ridges", "v33.1 automatic ridges", "Surveyed ridges")
    ):
        pen.text((10 + j * W, 30), h, font=font, fill="#29423a")
    example = []
    for idx, (sc, title) in enumerate(chosen):
        b = blocks[sc["id"]]
        tile = b["tile"]
        uid, im, roof, g, shift, tri = next(
            item
            for item in run.trial.prior.data.labels.crests.registered_roofs(
                run.DATA, tile, source["tiles"][tile]
            )
            if item[0] == sc["id"]
        )
        ground = run.trial.prior.data.labels.swiss_lines(tri, g, shift)
        added = b[run.AFTER]["lines"][len(b[run.BEFORE]["lines"]) :]
        ref = [{"points": p} for p in ground["ridge"]]
        kinds = [k for k in ("hip", "valley", "ridge") if run.trial.compare(k, ground[k], added, g)]
        example.append(
            dict(
                uid=uid,
                example=title,
                competingReferenceMatches=kinds,
                newLineM=[
                    round(float(np.linalg.norm(np.diff(r["points"], axis=0)) * g), 2) for r in added
                ],
            )
        )
        x0, y0, x1, y1 = roof.bounds
        scale = max((x1 - x0 + 12) / W, (y1 - y0 + 12) / H)
        left = (x0 + x1 - scale * W) / 2
        top = (y0 + y1 - scale * H) / 2

        def xy(p, origin=(left, top), step=scale):
            return [tuple(z) for z in (np.asarray(p) - origin) / step]

        caption_y = 53 + idx * (H + 34)
        pen.text((10, caption_y), title, font=font, fill="#153329")
        groups = [[p for p in b[v]["lines"] if p["kind"] == "ridge"] for v in V] + [ref]
        prior_ids = {r["id"] for r in b[run.BEFORE]["lines"]}
        for j, group in enumerate(groups):
            pic = im.transform(
                (W, H),
                Image.Transform.AFFINE,
                (scale, 0, left, 0, scale, top),
                resample=Image.Resampling.BICUBIC,
            ).convert("RGB")
            draw = ImageDraw.Draw(pic)
            for p in group:
                col = "#fff3d4" if j == 2 else "#ffbb4c" if p["id"] not in prior_ids else "#65efbb"
                draw.line(xy(p["points"]), fill="#24332c", width=4)
                draw.line(xy(p["points"]), fill=col, width=2)
            sheet.paste(pic, (j * W, caption_y + 25))
    sheet.save(OUT / "ridge-comparison.jpg", quality=94)
    return example


def table(stats, keys):
    out = [
        "| Roof sample | Feature | Marks | Misses | Confirmed false or extra | Length covered |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, label, kinds in keys:
        v = stats[key]
        for k in kinds:
            a, b = [v[t][k] for t in V]
            wrong = "extra" if k == "faces" else "contradicted"
            fp = f"{a[wrong]} → {b[wrong]}" if a.get(wrong) is not None else "ungraded"
            length = (
                f"{a['coveredM']:.1f} → {b['coveredM']:.1f} / {a['markedM']:.1f} m"
                if "markedM" in a
                else "—"
            )
            out.append(
                f"| {label} ({v['roofs']}) | {k} | {b['marked']} | {a['missed']} → {b['missed']} | {fp} | {length} |"
            )
    return out


def publish():
    stats = run.trial.old.read(OUT / "results.json")["panels"]
    fresh = stats["independent Bern"]
    a, b = [fresh[v] for v in V]
    source = run.trial.old.read(run.MANIFEST)
    tests = saved(OUT / "per-roof.json.gz")
    examples = drawing_examples(tests)
    doc = [
        "# Whole-wing ridge release",
        "",
        f"On {fresh['roofs']} previously unseen roofs, v33.1 covered {b['ridge']['coveredM'] - a['ridge']['coveredM']:.1f} m more surveyed ridge than v32.1. Ridge misses fell from {a['ridge']['missed']} to {b['ridge']['missed']}. False ridges rose from {a['ridge']['contradicted']} to {b['ridge']['contradicted']}. The number of fully correct roof diagrams rose from {a['complete']} to {b['complete']}. Among {b['valleyRoofs']} roofs with measured valleys, {b['completeWithValleys']} had every feature correct.",
        "",
        "The v33 trial added two real summits and four false summits on its first new Swiss test. The v33.1 release carries the ridge weights forward and presents additional summit points in the optional review overlay. We froze that choice before reserving a different survey sheet. The earlier trial panels below are component replays.",
        "",
        "## Measured automatic drawings",
        "",
        "Pairs read v32.1 → v33.1. Lines match once within 0.5 m and 10° with at least half of each line supported. The length score also credits partial traces. Faces match at 50% intersection over union. The complete-roof count requires all typed folds, apexes and faces to match without extra features.",
        "",
        *table(
            stats,
            [
                (
                    "independent Bern",
                    "Independent Bern-area survey",
                    ("ridge", "valley", "apex", "faces"),
                ),
                (
                    "replay human Mooroolbark",
                    "Mooroolbark human edits",
                    ("ridge", "valley", "apex", "faces"),
                ),
                ("replay new Bern", "First Bern-area test", ("ridge",)),
                ("replay new Christchurch", "First Christchurch test", ("ridge", "valley")),
                ("replay confirmation Bern", "Earlier Bern-area test", ("ridge",)),
            ],
        ),
        "",
        "Five local human drawings are partial. The local apex comparison uses marked ridge and hip junctions. The later Christchurch laser measurements verify individual folds. Additional unconfirmed lines on partial references are retained in the per-roof file.",
        "",
    ]
    if examples:
        doc += [
            "![Earlier and updated automatic ridges beside the Swiss survey](ridge-comparison.jpg)",
            "",
            "Amber marks a new automatic ridge. Green marks a retained ridge. The right column shows all surveyed ridges on each roof. The examples include the largest gain and a confirmed extra.",
            "",
        ]
    local = run.trial.old.read(run.trial.OUT / "29-cambridge-ridge.json")
    doc += [
        "## 29 Cambridge Road",
        "",
        f"The local human ridge runs {local['humanLengthM']:.1f} m. The automatic drawing still covers {local['v33']['lengthCoveredM']:.1f} m of it. The model’s ranked review lines cover {local['review']['lengthCoveredM']:.1f} m, but miss the endpoint tolerance. Comparing every generated full span with the signed reference identifies a candidate covering {local['geometricCandidate']['lengthCoveredM']:.1f} m. Only a subsequent human comparison identified that candidate.",
        "",
        "[Open the automatic drawing](http://127.0.0.1:3008/scenes?scene=house-30286&object=37ff5c02f77869d5&layer=model&valleys=wingridges&frame=all&lots=all&status=all) · [Source-aligned ridge comparison](../roof-wing-axes-v33/29-cambridge.jpg)",
        "",
        "## Next local training batch",
        "",
        "At 24 Cambridge Road the first review suggestion matches a missed human-marked valley. The six signed drawings remain evaluation examples. The local review batch pairs other Mooroolbark originals with proposed branch endpoints. Its addresses and images are disjoint from the signed evaluation frames.",
        "",
    ]
    reviews = json.loads((queue.OUT / "next-valley-reviews.json").read_bytes())["items"]
    for r in reviews:
        doc.append(
            f"- {r['address']} · [Original in Fieldwork]({r['fieldwork']}) · [Review overlay]({r['sceneReview']})"
        )
    doc += [
        "",
        "## Evidence",
        "",
        f"The new test uses four 2021 Swiss aerial tiles on survey sheet {run.SHEET}. Aerials and roof exteriors supplied the model input. Surveyed internal folds, summit coordinates and roof planes supplied the reference after the paired predictions were frozen. [Swiss survey download]({source['buildings']['url']}) · [Aerial tile identities](bern.json)",
        "",
        "[Per-roof scores](per-roof.csv) · [Frozen drawing identities](drawing-seal.json) · [Trial and previous comparisons](../roof-wing-axes-v33/README.md) · [Local review list](../roof-wing-axes-v33/next-valley-reviews.csv)",
        "",
        "To reproduce the confirmation with the registered assets, run the reserve, seal and score stages of `scripts.ml.training.confirm_wing_ridges`, followed by `scripts.ml.training.report_wing_ridges`.",
    ]
    (OUT / "README.md").write_text("\n".join(doc) + "\n")
    run.atomic_json(OUT / "examples.json", examples)


if __name__ == "__main__":
    publish()
