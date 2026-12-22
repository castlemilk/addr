"""Replay the previous and current branch model on human edits and complete geographically held-out roofs."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from shapely import union_all
from shapely.affinity import affine_transform, translate
from shapely.geometry import Polygon

from . import (
    fold_retrace as base,
)
from . import (
    roof_fold_detail,
)
from . import (
    scene_roof_network as network,
)
from . import (
    valley_branch_model as algorithm,
)
from . import (
    valley_branches as branch,
)
from .evaluate_fold_retrace import EXAMPLE, read
from .evaluate_valleys import compare, human_cases, valleys
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_fold_evidence import REVIEWS, read_review
from .scene_fold_model import compose
from .scene_training import atomic_json
from .training import swiss_valley_labels as survey
from .training.heldout_valley_roofs import surveyed_valleys
from .training.local_valley_review import inputs
from .training.train_valley_branches import folders
from .training.train_valleys import register_eaves

OUT = Path("docs/mooroolbark-residential/valley-branches")
HISTORY = OUT.parent / "valley-training"
FIELDWORK = "roof-graph-blind-da46c481c3-d045d69c"


def marks(roof, trace):
    return [r for r in roof if r.get("kind") == "valley"], [
        r for r in trace["visibleSeams"] if r.get("possibleKind") == "valley"
    ]


def review_queue(typed, candidates, gsd):
    # Score every visible suggestion, including duplicates. One-to-one matching can credit a mark only once.
    return [*typed, *[{**r, "kind": "valley"} for r in candidates]]


def metric(rows, frame):
    return valleys([{**r, "kind": "valley"} for r in rows], frame)


def total(rows, variants):
    return {k: dict(sum((Counter(r[k]) for r in rows), Counter())) for k in variants}


def local(out):
    fixed = read(HISTORY / "local-evaluation.json")
    rankings = {
        r["object"]: r for r in read(HISTORY / "human-trained-ranking.json")["heldOutRoofs"]
    }
    cases = []
    for rec, s, o, refs, complete, photo in human_cases(Path("data")):
        frame = s["pixel_to_meters"]
        truth = [p for k, p in refs if k == "valley"]
        roof = Polygon(o["ring"], o.get("holes") or [])
        archive = next(
            row["after"] for row in fixed["humanEdits"]["roofs"] if row["roof"] == o["id"]
        )
        old = base.scene_prediction(s, o, photo, branches=False)
        new = base.scene_prediction(s, o, photo, junctions=False)
        previous = compose(s, o, photo, old)
        current = compose(s, o, photo, new)
        prev_t, prev_r = marks(previous["lines"], old)
        new_t, new_r = marks(current["lines"], new)
        if (
            prev_t != archive["valleyPredictions"]["combined"]
            or prev_r != archive["valleyPredictions"]["possible"]
        ):
            raise ValueError("Historical production replay changed")
        old_rank = [
            {"points": p, "kind": "valley"}
            for p in rankings[o["id"]]["reviewCandidates"]["humanTrainedRanking"]
        ]
        old_pool, baseline, _ = inputs(s, o, photo)
        _, g = network.grid(s)
        detail = roof_fold_detail.registered_detail(s, photo, roof, g)
        pts, scores, labels, _ = algorithm.measure(photo, roof, g, detail)
        old_hyp = [{"points": p.tolist()} for p in np.concatenate((baseline, old_pool))]
        branch_rows = [{"points": p.tolist()} for p in pts]
        new_review = review_queue(new_t, new_r, g)
        # Compare two independent review rankings at precisely the previous two-extra-per-roof budget.
        # Stationary budget: the deployed queue may use saved machine geometry but never receives human edits.
        best = current["reviewQueue"]
        views = dict(
            beforeAuto=prev_t,
            afterAuto=new_t,
            beforeWithReview=review_queue(prev_t, prev_r, g),
            afterWithReview=new_review,
            beforeTwo=prev_t + old_rank,
            afterTwo=new_t + best,
        )
        original_pairs = dict(line_match_pairs(truth, metric(old_hyp, frame)))
        direct_pairs = {
            k: dict(line_match_pairs(truth, metric(v, frame))) for k, v in views.items()
        }
        raw_pairs = dict(line_match_pairs(truth, metric(branch_rows, frame)))
        labels_by_stroke = []
        for i, p in enumerate(truth):
            original = (
                "automatic"
                if i in direct_pairs["beforeAuto"]
                else "skipped"
                if i in original_pairs
                else "missing"
            )
            labels_by_stroke.append(
                dict(
                    index=i + 1,
                    baseline=original,
                    lengthM=round(float(np.linalg.norm(np.diff(p, axis=0))), 3),
                    nativeCmPerPixel=round(g * 100, 2),
                    newMeasurement=labels[raw_pairs[i]] if i in raw_pairs else None,
                    humanSourcePixels=(np.c_[p, [1, 1]] @ network.grid(s)[0]).round(3).tolist(),
                    candidateSourcePixels=pts[raw_pairs[i]].round(3).tolist()
                    if i in raw_pairs
                    else None,
                    candidateScore=round(float(scores[raw_pairs[i]]), 5)
                    if i in raw_pairs
                    else None,
                    availableAfter=i in raw_pairs or i in original_pairs,
                    **{k: i in hits for k, hits in direct_pairs.items()},
                )
            )
        if any(row["afterTwo"] and not row["beforeTwo"] for row in labels_by_stroke):
            priority_figure(out, photo, roof, labels_by_stroke, old_rank, best, o["id"])
        cases.append(
            dict(
                scene=s["id"],
                object=o["id"],
                title=s.get("title") or s.get("address") or s["id"],
                complete=complete,
                reviewSha256=rec["reviewSha256"],
                sourceSha256=s["image_sha256"],
                candidateMeasurements=len(pts),
                strokes=labels_by_stroke,
                selected={
                    k: v
                    for k, v in views.items()
                    if k in ("beforeAuto", "afterAuto", "afterWithReview", "afterTwo", "beforeTwo")
                },
                **{k: compare(refs, metric(rows, frame), complete) for k, rows in views.items()},
            )
        )
    report = dict(
        checkpoint=base.model_identity(junctions=False), perRoof=cases, totals=total(cases, views)
    )
    atomic_json(out / "human-edits.json", report)
    print("Human edits:", report["totals"], flush=True)


def priority_figure(out, photo, roof, strokes, old, new, object_id):
    lo = np.floor(roof.bounds[:2]).astype(int) - 5
    hi = np.ceil(roof.bounds[2:]).astype(int) + 5
    size = hi - lo
    scale = min(325 / size)
    w, h = np.rint(size * scale).astype(int)
    chip = photo.crop((*lo, *hi)).resize((w, h), Image.Resampling.BICUBIC)
    page = Image.new("RGB", (3 * w, h + 90), "#122322")
    ink = ImageDraw.Draw(page)
    human = [{"points": s["humanSourcePixels"]} for s in strokes]
    for i, (label, rows) in enumerate(
        (("Human valleys", human), ("Previous two checks", old), ("New two checks", new))
    ):
        pane = chip.copy()
        pen = ImageDraw.Draw(pane)
        for row in rows:
            a, b = (np.asarray(row["points"]) - lo) * [w / size[0], h / size[1]]
            if i == 0:
                pen.line([tuple(a), tuple(b)], fill="#7bfff0", width=3)
            else:
                delta = b - a
                n = np.linalg.norm(delta)
                for t in np.arange(0, n, 9):
                    pen.line(
                        [tuple(a + delta * t / n), tuple(a + delta * min(n, t + 6) / n)],
                        fill="#ffce65",
                        width=3,
                    )
        page.paste(pane, (w * i, 40))
        ink.text((w * i + 10, 10), label, fill="white", font=ImageFont.load_default(size=17))
    ink.text(
        (10, h + 53),
        "Mooroolbark  ·  The new shortlist includes the second human-marked valley.",
        fill="white",
        font=ImageFont.load_default(size=16),
    )
    page.save(out / f"priority-{object_id}.png")


def manchester(out):
    fixture = read(EXAMPLE / "source.json")
    s = read(Path("data/scenes") / fixture["scene"]["id"] / "latest.json")
    o = next(o for o in s["objects"] if o["id"] == fixture["object"]["id"])
    photo = network.read_source(Path("data/scenes") / s["id"], s)
    if (
        s["image_sha256"] != fixture["scene"]["image_sha256"]
        or s["model_signature"] != fixture["scene"]["model_signature"]
    ):
        raise ValueError("Manchester Road photo or footprint changed")
    roof = Polygon(o["ring"])
    g = network.grid(s)[1]
    cache = HISTORY / "imagery"
    detail = roof_fold_detail.registered_detail(s, photo, roof, g, cache)
    if not detail:
        raise ValueError("Missing registered detail")
    packet = REVIEWS / s["id"] / (o["id"] + ".json")
    _, seams, _, _ = read_review(packet, s, o, roof)
    truth = [(np.array(r["points"]) * g).tolist() for r in seams]
    pairs = {}
    for k, enabled in (("before", False), ("after", True)):
        trace = base.scene_prediction(
            s, o, photo, branches=enabled, detail_cache=cache, junctions=False
        )
        combined = compose(s, o, photo, trace)
        actual = combined["lines"] if combined["strategy"] == "augmented" else trace["lines"]
        typed, possible = marks(actual, trace)
        picks = review_queue(typed, possible, g)
        matches = line_match_pairs(truth, [(np.array(r["points"]) * g).tolist() for r in picks])
        pairs[k] = dict(
            typed=typed,
            possible=possible,
            assistedSeamMatches=[
                {"seam": seams[i]["id"], "model": picks[j]["id"]} for i, j in matches
            ],
            otherModelFolds=len(actual) - len(typed),
        )
    ref_actual = read(HISTORY / "local-evaluation.json")["picturedRoof"]["after"]
    if pairs["before"]["possible"] != ref_actual["possibleValleys"]:
        raise ValueError("The case must replay all three frozen suggestions")
    atomic_json(
        out / "255a.json",
        dict(
            scene=s["id"],
            object=o["id"],
            sourceSha256=s["image_sha256"],
            fieldworkItem=FIELDWORK,
            detail=detail[3],
            assistedReferenceSha256=hashlib.sha256(packet.read_bytes()).hexdigest(),
            assistedUnclassifiedSeams=len(seams),
            **pairs,
        ),
    )
    x, y, w, h = fixture["crop"]
    factor = 4
    chip, origin, ratio, _ = detail
    transform = (
        ratio / factor,
        0,
        (x - origin[0]) * ratio,
        0,
        ratio / factor,
        (y - origin[1]) * ratio,
    )
    original = photo.crop((x, y, x + w, y + h)).resize(
        (w * factor, h * factor), Image.Resampling.BICUBIC
    )
    signed = chip.convert("RGBA").transform(
        original.size, Image.Transform.AFFINE, transform, resample=Image.Resampling.BICUBIC
    )
    original.paste(signed, (0, 0), signed)
    W, H = original.size
    page = Image.new("RGB", (3 * W, H + 100), "#122322")
    ink = ImageDraw.Draw(page)
    for col, (caption, data) in enumerate(
        (("Registered aerial", None), ("Before", pairs["before"]), ("After", pairs["after"]))
    ):
        im = original.copy()
        d = ImageDraw.Draw(im)
        if data:
            for row in data["possible"] + data["typed"]:
                a, b = (np.array(row["points"]) - [x, y]) * factor
                delta = b - a
                span = np.linalg.norm(delta)
                color = "#ffcf69" if row.get("possibleKind") else "#f5a8ff"
                if row.get("possibleKind"):
                    for start in np.arange(0, span, 11):
                        d.line(
                            [
                                tuple(a + delta * start / span),
                                tuple(a + delta * min(span, start + 7) / span),
                            ],
                            fill=color,
                            width=3,
                        )
                else:
                    d.line([tuple(a), tuple(b)], fill=color, width=4)
        page.paste(im, (col * W, 43))
        ink.text(
            (col * W + 12, 11),
            caption
            + (
                f"   ·   {len(data['typed'])} drawn / {len(data['possible'])} to check"
                if data
                else ""
            ),
            font=ImageFont.load_default(size=18),
            fill="white",
        )
    ink.text(
        (12, H + 59),
        "255A Manchester Road      Gold dashes = check the fold type      Purple = automatic valley",
        font=ImageFont.load_default(size=19),
        fill="white",
    )
    page.save(out / "255a-before-after.png")
    print(
        "Manchester:",
        {
            k: [len(r["typed"]), len(r["possible"]), len(r["assistedSeamMatches"])]
            for k, r in pairs.items()
        },
        flush=True,
    )


def outcome(refs, world, tri):
    pairs = line_match_pairs(refs, world.tolist())
    matched = {j for _, j in pairs}
    extras = np.asarray([p for i, p in enumerate(world) if i not in matched]).reshape(-1, 2, 2)
    kind = survey.classify(extras, tri) if len(extras) else np.empty(0, int)
    return dict(
        matched=len(pairs),
        missed=len(refs) - len(pairs),
        drawn=len(world),
        unmatched=len(extras),
        confirmedFalsePositives=int(np.isin(kind, (0, 2)).sum()),
        confirmedSteps=int((kind == 2).sum()),
        unmatchedOnTrough=int((kind == 1).sum()),
        unresolved=int((kind < 0).sum()),
    )


def score_tile(job):
    k, spec, folder, out = job
    cv2.setNumThreads(1)
    survey.verify(folder / (k + ".tif"), spec)
    size = 4238
    g = 1000 / size
    with rasterio.open(folder / (k + ".tif")) as ds:
        photo = Image.fromarray(
            np.moveaxis(
                ds.read((1, 2, 3), out_shape=(3, size, size), resampling=Resampling.average), 0, 2
            )
        )
    cases = []
    for ident, raw in read(folder / (k + ".roofs.json")):
        tri = np.asarray(raw)
        roof = union_all([Polygon(t[:, :2]) for t in tri])
        if roof.geom_type != "Polygon" or not roof.is_valid or not 35 <= roof.area <= 1600:
            continue
        poly = affine_transform(roof, [1 / g, 0, 0, -1 / g, -0.5, size - 0.5])
        shift = register_eaves(photo, poly, g)
        poly = translate(poly, xoff=shift[0], yoff=shift[1])
        before = base.predict(photo, poly, g, branches=False)
        after = algorithm.refine(before, photo, poly, g)
        refs = surveyed_valleys(tri)
        row = dict(building=ident, marked=len(refs))
        for kstage, trace in (("before", before), ("after", after)):
            automatic, review = marks(trace["lines"], trace)
            for suffix, rows in (
                ("Auto", automatic),
                ("WithReview", review_queue(automatic, review, g)),
            ):
                xy = (np.asarray([r["points"] for r in rows]).reshape(-1, 2, 2) - shift + 0.5) * g
                xy[:, :, 1] = 1000 - xy[:, :, 1]
                row[kstage + suffix] = outcome(refs, xy, tri)
        cases.append(row)
    variants = ("beforeAuto", "afterAuto", "beforeWithReview", "afterWithReview")
    result = dict(
        tile=k,
        checkpointSha256=branch.checkpoint()[1],
        policySha256=branch.selection_policy()[1],
        roofs=len(cases),
        valleys=sum(r["marked"] for r in cases),
        totals=total(cases, variants),
        perRoof=cases,
    )
    if k == "2600-1199":
        previous = read(HISTORY / "heldout-roofs.json")
        for name, num in previous["totals"]["after"].items():
            if result["totals"]["beforeAuto"].get(name, 0) != num:
                raise ValueError("Held-out baseline changed: " + name)
    atomic_json(out / (k + ".json"), result)
    print(k, result["roofs"], result["valleys"], result["totals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("local", "heldout"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    report = read(branch.WEIGHTS.with_suffix(".json"))
    if report["checkpointSha256"] != branch.checkpoint()[1]:
        raise ValueError("Unfrozen model")
    if args.stage == "local":
        local(args.out)
        manchester(args.out)
    else:
        jobs = [
            (k, s, f, args.out)
            for f, manifest in folders()
            for k, s in manifest["tiles"].items()
            if s["split"] == "test"
        ]
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(score_tile, jobs))
