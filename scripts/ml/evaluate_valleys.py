"""Replay the two frozen models on local human edits and the Manchester Road scene."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from . import fold_retrace as model
from . import roof_fold_detail
from . import scene_roof_network as network
from .evaluate_fold_retrace import EXAMPLE, HUMANS, read
from .experiments.roof_benchmark.fold_coverage import coverage
from .experiments.roof_benchmark.reviews import line_match_pairs
from .reference_registry import LABEL_TIERS, review_tier
from .scene_fold_evidence import REVIEWS, read_review
from .scene_fold_model import compose
from .scene_training import atomic_json


def valleys(lines, frame):
    return [
        (np.c_[r["points"], [1, 1]] @ frame).tolist() for r in lines if r.get("kind") == "valley"
    ]


def compare(refs, predicted, checked):
    truth = [p for k, p in refs if k == "valley"]
    other = [p for k, p in refs if k in ("ridge", "hip")]
    pairs = line_match_pairs(truth, predicted)
    used = {j for _, j in pairs}
    unmatched = [p for j, p in enumerate(predicted) if j not in used]
    wrong_type = len(line_match_pairs(other, unmatched))
    confirmed = len(unmatched) if checked else wrong_type
    cov = coverage(truth, predicted)["human"]
    return {
        "marked": len(truth),
        "matched": len(pairs),
        "missed": len(truth) - len(pairs),
        "drawn": len(predicted),
        "confirmedFalsePositives": confirmed,
        "wrongType": wrong_type,
        "unresolved": len(unmatched) - confirmed,
        "markedM": round(cov["totalM"], 4),
        "matchedM": round(cov["matchedM"], 4),
    }


def reviewed_segments(edit):
    """Use every line on a checked roof, or only changed lines from a partial edit."""

    def edges(graph):
        return [
            (line["kind"], [graph["vertices"][line[k]][:2] for k in ("a", "b")])
            for line in graph["edges"]
        ]

    def key(edge):
        kind, endpoints = edge
        return kind, tuple(sorted(tuple(round(float(x), 4) for x in pt) for pt in endpoints))

    current = edges(edit)
    if edit.get("checked"):
        return current
    baseline = edit.get("baseline")
    if not isinstance(baseline, dict) or "edges" not in baseline or "vertices" not in baseline:
        return []
    inherited = {key(e) for e in edges(baseline)}
    return [e for e in current if key(e) not in inherited]


def human_cases(root):
    for record in read(HUMANS)["cases"]:
        directory = root / "scenes" / record["scene"]
        path = directory / "review.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["reviewSha256"]:
            raise ValueError("Frozen human edit changed")
        review, scene = read(path), read(directory / "latest.json")
        if (
            scene["model_signature"] != record["signature"]
            or scene["image_sha256"] != record["sourceSha256"]
            or review["model_signature"] != scene["model_signature"]
        ):
            raise ValueError("Mismatched scene/reference identity")
        original = next(o for o in scene["objects"] if o["id"] == record["modelObject"])
        edit = next(o for o in review["objects"] if o["id"] == record["reviewObject"])
        tier, _, independent = review_tier(
            edit, original["ring"], model_verified=True, model_holes=original.get("holes") or []
        )
        if tier not in LABEL_TIERS or not independent:
            raise ValueError("Independent human geometry required")
        marks = edit["roof_line_edits"]
        refs = [
            (e["kind"], [marks["vertices"][e[k]][:2] for k in ("a", "b")]) for e in marks["edges"]
        ]
        yield (
            record,
            scene,
            original,
            refs,
            bool(marks.get("checked")),
            network.read_source(directory, scene),
        )


def local(root):
    rows = []
    for record, scene, original, refs, checked, photo in human_cases(root):
        frame = np.asarray(scene["pixel_to_meters"])
        prior = network.machine_lines(original, network.grid(scene)[0])
        row = {
            "scene": scene["id"],
            "roof": original["id"],
            "checked": checked,
            "reviewSha256": record["reviewSha256"],
            "sourceSha256": scene["image_sha256"],
        }
        for version, specialist in (("before", False), ("after", True)):
            trace = model.scene_prediction(
                scene, original, photo, specialist=specialist, branches=False
            )
            raw = trace["lines"] if trace else []
            combined = (
                compose(scene, original, photo, trace)
                if trace
                else {"strategy": "geometry", "lines": prior}
            )
            views = {
                "image": raw,
                "combined": combined["lines"],
                "modelButton": combined["lines"] if combined["strategy"] == "augmented" else raw,
            }
            row[version] = {
                name: compare(refs, valleys(lines, frame), row["checked"])
                for name, lines in views.items()
            }
            review_seams = [
                r
                for r in (trace or {}).get("visibleSeams", [])
                if r.get("possibleKind") == "valley"
            ]
            review_metric = valleys([{**r, "kind": "valley"} for r in review_seams], frame)
            row[version]["reviewWithImage"] = compare(
                refs, valleys(raw, frame) + review_metric, checked
            )
            row[version]["rawReviewCandidates"] = len(review_seams)
            row[version]["strategy"] = combined["strategy"]
            row[version]["valleyPredictions"] = {
                "image": [r for r in raw if r["kind"] == "valley"],
                "combined": [r for r in combined["lines"] if r["kind"] == "valley"],
                "possible": review_seams,
            }
        rows.append(row)
    totals = {
        v: {
            k: dict(sum((Counter(r[v][k]) for r in rows), Counter()))
            for k in ("image", "combined", "modelButton", "reviewWithImage")
        }
        for v in ("before", "after")
    }
    return {"roofs": rows, "totals": totals}


def human_sheet(root, report, output):
    tile, height, gap = 277, 190, 9
    page = Image.new(
        "RGB", (3 * (tile + gap) + gap, 52 + len(report["roofs"]) * (height + 38) + 32), "#17232c"
    )
    ink = ImageDraw.Draw(page)
    heading = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    for i, title in enumerate(
        ("Human-marked valleys", "Previous image model", "New image model + review")
    ):
        ink.text((gap + i * (tile + gap), 16), title, font=heading, fill="white")
    for i, ((_, scene, obj, refs, _, photo), row) in enumerate(
        zip(human_cases(root), report["roofs"], strict=True)
    ):
        forward, _ = network.grid(scene)
        marked = [
            {"points": (np.c_[p, [1, 1]] @ forward).tolist(), "human": True}
            for kind, p in refs
            if kind == "valley"
        ]
        before = row["before"]["valleyPredictions"]
        after = row["after"]["valleyPredictions"]
        low = np.floor(np.asarray(obj["ring"]).min(axis=0) - 4)
        high = np.ceil(np.asarray(obj["ring"]).max(axis=0) + 4)
        center = (low + high) / 2
        scale = min(tile / (high[0] - low[0]), height / (high[1] - low[1]))
        origin = center - np.array([tile, height]) / (2 * scale)
        chip = photo.transform(
            (tile, height),
            Image.Transform.AFFINE,
            (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
            resample=Image.Resampling.BICUBIC,
        ).convert("RGB")
        top = 48 + i * (height + 38)
        label = (scene.get("title") or scene["id"]).replace("Unit UNIT ", "Unit ")
        if scene["id"] == "house-30286":
            label = "27 Cambridge Road model house · saved scene title is 29 Cambridge Road"
        if scene["id"].startswith("mooroolbark-"):
            label = "Mooroolbark shared aerial · roof " + obj["id"][:8]
        ink.text((gap, top), f"{label}   ·   {len(marked)} marked", font=small, fill="white")
        for col, lines in enumerate((marked, before["image"], after["image"] + after["possible"])):
            pane = chip.copy()
            draw = ImageDraw.Draw(pane)
            for r in lines:
                a, b = (np.asarray(r["points"]) - origin) * scale
                if r.get("possibleKind") == "valley":
                    span = np.linalg.norm(b - a)
                    for t in np.arange(0, span, 8):
                        draw.line(
                            [
                                tuple(a + (b - a) * t / span),
                                tuple(a + (b - a) * min(t + 5, span) / span),
                            ],
                            fill="#ffb85a",
                            width=3,
                        )
                else:
                    draw.line(
                        [tuple(a), tuple(b)],
                        fill="#79f2db" if r.get("human") else "#ff94ff",
                        width=3,
                    )
            page.paste(pane, (gap + col * (tile + gap), top + 23))
    ink.text(
        (gap, page.height - 28),
        "Turquoise = human valley    Purple = automatic valley    Dashed amber = possible valley",
        font=small,
        fill="white",
    )
    page.save(output)


def figure(photo, crop, before, after, path, detail=None):
    x, y, w, h = crop
    factor = 4
    chip = (
        photo.crop((x, y, x + w, y + h))
        .convert("RGB")
        .resize((w * factor, h * factor), Image.Resampling.BICUBIC)
    )
    if detail is not None:
        finer, origin, ratio, _ = detail
        transform = (
            ratio / factor,
            0,
            (x - origin[0]) * ratio,
            0,
            ratio / factor,
            (y - origin[1]) * ratio,
        )
        registered = finer.convert("RGBA").transform(
            chip.size, Image.Transform.AFFINE, transform, resample=Image.Resampling.BICUBIC
        )
        chip.paste(registered, (0, 0), registered)
    width, height = chip.size
    page = Image.new("RGB", (3 * width, height + 94), "#17232c")
    ink = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=19)
    for index, (name, rows) in enumerate(
        (("Original aerial", []), ("Previous model", before), ("Valley-trained model", after))
    ):
        im = chip.copy()
        draw = ImageDraw.Draw(im)
        for row in rows:
            a, b = (np.asarray(row["points"]) - [x, y]) * factor
            kind = row.get("kind")
            if row.get("possibleKind") == "valley":
                norm = np.linalg.norm(b - a)
                for dist in np.arange(0, norm, 10):
                    draw.line(
                        [
                            tuple(a + (b - a) * dist / norm),
                            tuple(a + (b - a) * min(dist + 6, norm) / norm),
                        ],
                        fill="#ffb85a",
                        width=3,
                    )
            elif kind:
                color = "#ff94ff" if kind == "valley" else "#bde5e1"
                draw.line([tuple(a), tuple(b)], fill=color, width=4 if kind == "valley" else 2)
        left = index * width
        page.paste(im, (left, 38))
        ink.text((left + 10, 9), name, font=font, fill="white")
    ink.text(
        (12, height + 56),
        "Purple = model valley     Dashed amber = possible valley for review     Pale blue = other model folds",
        font=font,
        fill="white",
    )
    page.save(path)


def example(root, out):
    fixture = read(EXAMPLE / "source.json")
    expected, obj = fixture["scene"], fixture["object"]
    scene = read(root / "scenes" / expected["id"] / "latest.json")
    if (
        scene["model_signature"] != expected["model_signature"]
        or scene["image_sha256"] != expected["image_sha256"]
    ):
        raise ValueError("Manchester Road source changed")
    photo = network.read_source(root / "scenes" / scene["id"], scene)
    # Archive the independent source tile used by the viewer; it contains no annotation.
    cache = (
        Path(__file__).resolve().parents[2] / "docs/mooroolbark-residential/valley-training/imagery"
    )
    sources = read(cache / "source.json")
    original_tile = cache / sources["file"]
    if hashlib.sha256(original_tile.read_bytes()).hexdigest() != sources["sha256"]:
        raise ValueError("Manchester Road detail image changed")
    detail = roof_fold_detail.registered_detail(
        scene, photo, Polygon(obj["ring"]), network.grid(scene)[1], cache
    )
    if detail is None:
        raise ValueError("The detailed aerial no longer registers to the original")
    output, layers = {}, []
    for name, specialist in (("before", False), ("after", True)):
        trace = model.scene_prediction(
            scene, obj, photo, specialist=specialist, branches=False, detail_cache=cache
        )
        combined = compose(scene, obj, photo, trace)
        raw = combined["lines"] if combined["strategy"] == "augmented" else trace["lines"]
        candidates = [r for r in trace["visibleSeams"] if r.get("possibleKind") == "valley"]
        layers.append(raw + candidates)
        output[name] = {
            "model": trace["version"],
            "checkpointSha256": trace["checkpointSha256"],
            "detailImagery": trace.get("detailImagery"),
            "candidateCount": trace["candidateCount"],
            "typedValleys": sum(r["kind"] == "valley" for r in raw),
            "valleyReviewCount": len(candidates),
            "strategy": combined["strategy"],
            "drawing": raw,
            "possibleValleys": candidates,
        }
    # An assisted seam can verify position, but cannot verify the valley type.
    packet = REVIEWS / scene["id"] / (obj["id"] + ".json")
    _, seams, _, _ = read_review(packet, scene, obj, Polygon(obj["ring"]))
    gsd = network.grid(scene)[1]
    truth = [(np.asarray(r["points"]) * gsd).tolist() for r in seams]
    predicted = [
        (np.asarray(r["points"]) * gsd).tolist() for r in output["after"]["possibleValleys"]
    ]
    matched = line_match_pairs(truth, predicted)
    output["assistedPositionCheck"] = {
        "referenceSha256": hashlib.sha256(packet.read_bytes()).hexdigest(),
        "untypedSeams": len(seams),
        "matched": [
            {"seam": seams[i]["id"], "candidate": output["after"]["possibleValleys"][j]["id"]}
            for i, j in matched
        ],
    }
    figure(photo, fixture["crop"], *layers, out / "255a-valleys.png", detail)
    return {
        "scene": scene["id"],
        "object": obj["id"],
        "sourceSha256": scene["image_sha256"],
        **output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/mooroolbark-residential/valley-training")
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    report = {
        "models": {
            v: model.model_identity(s, branches=False)
            for v, s in (("before", False), ("after", True))
        },
        "humanEdits": local(args.data),
        "picturedRoof": example(args.data, args.out),
    }
    human_sheet(args.data, report["humanEdits"], args.out / "six-human-edits.jpg")
    atomic_json(args.out / "local-evaluation.json", report)
    print(json.dumps(report["humanEdits"]["totals"], indent=2))
    for v in ("before", "after"):
        r = report["picturedRoof"][v]
        print("255A", v, {k: r[k] for k in ("typedValleys", "valleyReviewCount", "strategy")})
