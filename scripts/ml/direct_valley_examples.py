"""Render registered holdout examples and verify the assisted Manchester comparison separately."""

import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from . import direct_valley_inference as direct
from . import scene_roof_network as network
from . import valley_traces as v7
from .evaluate_fold_retrace import EXAMPLE
from .evaluate_valley_endpoints import line_stats
from .evaluate_valley_review import pixel_references
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_fold_evidence import REVIEWS, read_review
from .scene_training import atomic_json
from .training import valley_trace_regions as regions
from .training.evaluate_direct_valleys import OUT, PREVIOUS, read, verified_card
from .training.prepare_direct_valleys import digest
from .training.train_valley_traces import baseline
from .training.valley_endpoint_cases import snapshot
from .valley_trace_examples import font

W, H = 322, 210
PAD, GAP = 21, 8


def render(photo, roof, g, lines, color):
    x, y, xx, yy = roof.bounds
    width = max((xx - x) + 3.2 / g, ((yy - y) + 3.2 / g) * W / H)
    left, top = (x + xx - width) / 2, (y + yy - width * H / W) / 2
    ratio = width / W
    img = photo.transform(
        (W, H), Image.Transform.AFFINE, (ratio, 0, left, 0, ratio, top), Image.Resampling.BILINEAR
    )
    pen = ImageDraw.Draw(img)

    def screen(coords):
        return [tuple(p) for p in ((np.array(coords) - [left, top] + 0.5) / ratio - 0.5)]

    for coords in lines:
        a, b = screen(coords)
        pen.line((a, b), fill="#192529", width=5)
        pen.line((a, b), fill=color, width=3)
        for px, py in (a, b):
            pen.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
    return img


def external_examples():
    records = sorted(
        json.loads(gzip.decompress((OUT / "verify-roofs.json.gz").read_bytes())),
        key=lambda r: (r["area"], r["building"]),
    )
    tests = [
        (
            "Bern",
            lambda r: (
                r["v8"]["matched"] > r["v7"]["matched"]
                and r["v8"]["reachingCorrectEave"] > r["v7"]["reachingCorrectEave"]
            ),
        ),
        ("Christchurch", lambda r: r["v8"]["matched"] < r["v7"]["matched"]),
    ]
    for country, criterion in tests:
        selected = next(
            r for r in records if r["region"] == country and 1 <= r["marked"] <= 4 and criterion(r)
        )
        job = next(j for j in regions.jobs() if j[0] == selected["area"])
        case = next(v for v in regions.roofs(job) if v[0] == selected["building"])
        ident, photo, roof, g, refs, world, _ = case
        trace, checks = baseline(snapshot(photo, roof, g), photo, roof, g)
        folded, queue = v7.propose(photo, roof, g, checks, trace["lines"])
        old = [p["points"] for p in folded if p["kind"] == "valley"] + [p["points"] for p in queue]
        new = [p["points"] for p in direct.predict(photo, roof, g)["lines"]]
        if any(
            len(line_match_pairs(refs, world(guess).tolist())) != selected[k]["matched"]
            for k, guess in (("v7", old), ("v8", new))
        ):
            raise ValueError("The illustrative predictions differ from the scored roof")
        yield (
            country + (" survey" if country == "Bern" else " laser reference"),
            photo,
            roof,
            g,
            [pixel_references(refs, world).tolist(), old, new],
            selected,
        )


def local_example():
    row = next(r for r in read(OUT / "human-edits.json")["roofs"] if r["scene"] == "house-25822")
    folder = Path("data/scenes") / row["scene"]
    scene = read(folder / "latest.json")
    obj = next(o for o in scene["objects"] if o["id"] == row["object"])
    photo = network.read_source(folder, scene)
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    g = network.grid(scene)[1]
    return (
        "7 Greenville Street · human edit",
        photo,
        roof,
        g,
        [
            row["referencePixels"],
            row["v7Pixels"],
            [r["points"] for r in direct.predict(photo, roof, g)["lines"]],
        ],
        row,
    )


def manchester():
    source = read(EXAMPLE / "source.json")
    folder = Path("data/scenes") / source["scene"]["id"]
    scene = read(folder / "latest.json")
    obj = next(o for o in scene["objects"] if o["id"] == source["object"]["id"])
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    photo = network.read_source(folder, scene)
    g = network.grid(scene)[1]
    prior = read(PREVIOUS / "manchester.json")
    packet = REVIEWS / scene["id"] / (obj["id"] + ".json")
    if digest(packet) != prior["referenceSha256"] or scene["image_sha256"] != prior["sourceSha256"]:
        raise ValueError("The assisted drawing or registered source changed")
    _, seams, _, _ = read_review(packet, scene, obj, roof)
    lines = direct.predict(photo, roof, g)["lines"]
    a = [(np.asarray(s["points"]) * g).tolist() for s in seams]
    b = [(np.asarray(s["points"]) * g).tolist() for s in lines]
    pairs = dict(line_match_pairs(a, b))
    i = next(i for i, r in enumerate(seams) if r["id"] == "middle-west-return")
    atomic_json(
        OUT / "manchester.json",
        dict(
            reference=prior["reference"],
            referenceSha256=digest(packet),
            sourceSha256=scene["image_sha256"],
            markedSeams=len(seams),
            v7=prior["after"]["twoChecks"],
            v8=dict(
                drawn=len(lines),
                matchedSeams=len(pairs),
                middleWest=line_stats(seams[i]["points"], lines[pairs[i]]["points"], g)
                if i in pairs
                else None,
            ),
            directLines=lines,
        ),
    )


def main():
    card = verified_card()
    examples = list(external_examples()) + [local_example()]
    pic = Image.new(
        "RGB", (2 * PAD + 3 * W + 2 * GAP, 87 + len(examples) * (H + 50) + PAD), "#172320"
    )
    pen = ImageDraw.Draw(pic)
    pen.text((PAD, 14), "Roof valleys on the original aerial", font=font(26, True), fill="#f0f4e8")
    for col, (title, color) in enumerate(
        [
            ("Marked reference", "#e7f1dd"),
            ("v7 and its review checks", "#f9ba71"),
            ("Direct model v8", "#63e3d7"),
        ]
    ):
        pen.text((PAD + col * (W + GAP), 56), title, font=font(17, True), fill=color)
    selected = []
    for i, (label, photo, roof, g, groups, row) in enumerate(examples):
        y = 82 + i * (H + 50)
        marked = len(groups[0])
        pen.text((PAD, y + 3), label, font=font(17, True), fill="#f0f4e8")
        for j, k in enumerate(("v7", "v8"), start=1):
            pen.text(
                (PAD + j * (W + GAP), y + 3),
                f"{row[k]['matched']} of {marked} marked valleys matched",
                font=font(16),
                fill="#d5e3d8",
            )
        for j, lines in enumerate(groups):
            pic.paste(
                render(photo, roof, g, lines, ("#f5f8ec", "#f6ac59", "#4edbcf")[j]),
                (PAD + j * (W + GAP), y + 32),
            )
        selected.append(
            dict(
                title=label,
                area=row.get("area", row.get("scene")),
                roof=row.get("building", row.get("object")),
                marks=marked,
                v7Matched=row["v7"]["matched"],
                v8Matched=row["v8"]["matched"],
            )
        )
    pic.save(OUT / "examples.jpg", quality=94, subsampling=0)
    atomic_json(
        OUT / "examples.json", dict(checkpointSha256=card["checkpointSha256"], examples=selected)
    )
    manchester()


if __name__ == "__main__":
    main()
