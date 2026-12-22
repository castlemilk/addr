"""Replay the released two-check queue and the new junction model on identical physical roofs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from . import fold_retrace as base
from . import roof_fold_detail, valley_junctions, valley_priority
from . import scene_roof_network as network
from .evaluate_fold_retrace import EXAMPLE, read
from .evaluate_valley_branches import FIELDWORK, HISTORY, marks, metric, outcome, total
from .evaluate_valley_branches import OUT as PREVIOUS
from .evaluate_valleys import compare, human_cases
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_fold_evidence import REVIEWS, read_review
from .scene_fold_model import compose
from .scene_training import atomic_json
from .training import heldout_linz_branches as linz
from .training import swiss_valley_labels as survey
from .training import train_fold_retrace as nz
from .training.heldout_valley_roofs import surveyed_valleys
from .training.train_valley_branches import CACHE, folders
from .training.train_valley_junctions import CONFIRM, WORK, registered_roofs, world_points
from .training.valley_junction_lidar import RESERVE

OUT = PREVIOUS.parent / "valley-junctions"
VARIANTS = [name + view for name in ("before", "after") for view in ("Auto", "Two", "All")]


def views(drawing, trace, queue):
    typed, possible = marks(drawing, trace)
    return dict(Auto=typed, Two=[*typed, *queue], All=[*typed, *possible])


def independent_drawings(photo, roof, gsd):
    before = base.predict(photo, roof, gsd, junctions=False)
    after = valley_junctions.refine(before, photo, roof, gsd)
    result = {}
    for name, tr in (("before", before), ("after", after)):
        q = valley_priority.next_checks(photo, roof, gsd, [], tr["lines"], tr)
        result.update({name + k: v for k, v in views(tr["lines"], tr, q).items()})
    if len(result["beforeTwo"]) != len(result["afterTwo"]):
        raise ValueError("The two versions used different review budgets")
    return result


def cohort(rows, **context):
    return dict(
        **context,
        beforeModel=base.model_identity(junctions=False),
        afterModel=base.model_identity(endpoints=False),
        implementationSha256=base.implementation_digest(),
        roofs=len(rows),
        marked=sum(r["marked"] for r in rows),
        totals=total(rows, VARIANTS),
        perRoof=rows,
    )


def replay_previous(rows, old):
    if len(rows) != len(old["perRoof"]):
        raise ValueError("Changed roof count")
    for row, prev in zip(rows, old["perRoof"], strict=True):
        if row["building"] != prev["building"] or row["marked"] != prev["marked"]:
            raise ValueError("Changed held-out roof or reference set")
        for new_key, old_key in (("beforeAuto", "afterAuto"), ("beforeAll", "afterWithReview")):
            if row[new_key] != prev[old_key]:
                raise ValueError(f"Previous result changed on {row['building']} / {new_key}")


def swiss(job):
    key, spec, folder, destination = job
    cv2.setNumThreads(1)
    cases = []
    for ident, photo, roof, gsd, shift, tri in registered_roofs(folder, key, spec):
        runs = independent_drawings(photo, roof, gsd)
        truth = surveyed_valleys(tri)
        row = dict(building=ident, marked=len(truth))
        for variant, lines in runs.items():
            pts = [r["points"] for r in lines]
            row[variant] = outcome(truth, world_points(pts, shift, gsd), tri)
        cases.append(row)
    historic = PREVIOUS / (key + ".json")
    if historic.is_file():
        replay_previous(cases, read(historic))
    data = cohort(
        cases, tile=key, previouslyReported=historic.is_file(), sourceSha256=spec["sha256"]
    )
    atomic_json(destination / (key + ".json"), data)
    print(
        key,
        data["roofs"],
        data["marked"],
        [(k, v["missed"], v["confirmedFalsePositives"]) for k, v in data["totals"].items()],
        flush=True,
    )


def heldout(destination):
    destination.mkdir(exist_ok=True, parents=True)
    manifest = read(CONFIRM)
    source_manifest = survey.MANIFEST
    survey.MANIFEST = CONFIRM
    try:
        survey.ensure_partitions(WORK)
    finally:
        survey.MANIFEST = source_manifest
    groups = folders() + [(WORK, manifest)]
    jobs = [
        (k, s, f, destination)
        for f, m in groups
        for k, s in m["tiles"].items()
        if s["split"] == "test"
    ]
    train = {k for _, m in groups for k, s in m["tiles"].items() if s["split"] != "test"}
    if train.intersection(k for k, _, _, _ in jobs) or len(jobs) != len({k for k, _, _, _ in jobs}):
        raise ValueError("Geographic split collision")
    nz_jobs = [j for j in nz.jobs_for(CACHE, 55) if j[1] == "test"]
    with ProcessPoolExecutor(max_workers=9) as pool:
        tiles = [pool.submit(swiss, j) for j in jobs]
        nz_rows = [
            r
            for block in pool.map(
                partial(linz.score_window, drawings=independent_drawings), nz_jobs
            )
            for r in block
        ]
        replay_previous(nz_rows, read(PREVIOUS / "christchurch.json"))
        nz_data = cohort(
            nz_rows,
            windows=[j[0] for j in nz_jobs],
            nativeMeasurableSegments=sum(r["measurable"] for r in nz_rows),
        )
        atomic_json(destination / "christchurch.json", nz_data)
        print("Christchurch", nz_data["totals"], flush=True)
        extra = read(RESERVE)
        original_ids = set().union(*(j[2] for j in nz.jobs_for(CACHE, 55)))
        if original_ids.intersection(i for ids in extra.values() for i in ids):
            raise ValueError("Previously sampled building in Christchurch confirmation")
        confirmation = [(j[0], "test", set(extra[j[0]]), CACHE) for j in nz_jobs]
        extra_rows = [
            r
            for block in pool.map(
                partial(linz.score_window, drawings=independent_drawings), confirmation
            )
            for r in block
        ]
        result = cohort(
            extra_rows,
            windows=list(extra),
            frozenBuildingListSha256=hashlib.sha256(RESERVE.read_bytes()).hexdigest(),
            nativeMeasurableSegments=sum(r["measurable"] for r in extra_rows),
        )
        atomic_json(destination / "christchurch-confirmation.json", result)
        print("Christchurch confirmation", result["totals"], flush=True)
        for f in tiles:
            f.result()
    unique = set()
    for key, _, _, _ in jobs:
        ids = {r["building"] for r in read(destination / (key + ".json"))["perRoof"]}
        if unique.intersection(ids):
            raise ValueError("Building counted twice")
        unique.update(ids)


def scene_views(s, o, photo):
    out, picks = {}, {}
    for version, flag in (("before", False), ("after", True)):
        tr = base.scene_prediction(s, o, photo, junctions=flag, endpoints=False)
        model = compose(s, o, photo, tr)
        q = model["reviewQueue"]
        out.update({version + k: v for k, v in views(model["lines"], tr, q).items()})
        picks[version] = dict(
            shortlist=q,
            possible=[r for r in tr["visibleSeams"] if r.get("possibleKind") == "valley"],
        )
    return out, picks


def local():
    old = {r["object"]: r for r in read(PREVIOUS / "human-edits.json")["perRoof"]}
    cases = []
    for rec, s, o, refs, complete, photo in human_cases(Path("data")):
        frame = s["pixel_to_meters"]
        runs, picks = scene_views(s, o, photo)
        truth = [p for k, p in refs if k == "valley"]
        results = {k: compare(refs, metric(v, frame), complete) for k, v in runs.items()}
        for current, previous in (
            ("beforeAuto", "afterAuto"),
            ("beforeTwo", "afterTwo"),
            ("beforeAll", "afterWithReview"),
        ):
            if results[current] != old[o["id"]][previous]:
                raise ValueError("Local baseline diverged on " + o["id"])
        points = [(np.c_[p, [1, 1]] @ network.grid(s)[0]).round(3).tolist() for p in truth]
        hits = {
            k: [i + 1 for i, _ in line_match_pairs(truth, metric(v, frame))]
            for k, v in runs.items()
        }
        cases.append(
            dict(
                scene=s["id"],
                object=o["id"],
                address=s.get("title") or s["id"],
                complete=complete,
                marked=len(truth),
                sourceSha256=s["image_sha256"],
                humanEditSha256=rec["reviewSha256"],
                humanSourcePixels=points,
                matchedMarks=hits,
                review=picks,
                **results,
            )
        )
        if s["id"] == "house-25822":
            roof = Polygon(o["ring"])
            panel(
                OUT / "greenville.png",
                photo,
                roof,
                [
                    ("Human valleys", [(p, str(i + 1), "#75f7d7") for i, p in enumerate(points)]),
                    (
                        "Previous two checks",
                        [(r["points"], "", "#ffba68") for r in picks["before"]["shortlist"]],
                    ),
                    (
                        "New two checks",
                        [(r["points"], "", "#ffba68") for r in picks["after"]["shortlist"]],
                    ),
                    (
                        "All four suggestions",
                        [(r["points"], "", "#ffba68") for r in picks["after"]["possible"]],
                    ),
                ],
                "7 Greenville Street",
                "The first two checks find marks 1 and 2. The full model overlay also shows 3 and 4.",
            )
    result = cohort(cases)
    atomic_json(OUT / "human-edits.json", result)
    print("Human edits", result["totals"], flush=True)


def panel(path, photo, roof, columns, title, caption):
    lo = np.floor(roof.bounds[:2]).astype(int) - 5
    hi = np.ceil(roof.bounds[2:]).astype(int) + 6
    size = hi - lo
    factor = min(320 / size[0], 400 / size[1])
    w, h = np.rint(size * factor).astype(int)
    pixels = photo.crop((*lo, *hi)).resize((w, h), Image.Resampling.BICUBIC)
    margin = 14
    paper = Image.new("RGB", (len(columns) * (w + margin) + margin, h + 120), "#132323")
    ink = ImageDraw.Draw(paper)

    def font(px):
        return ImageFont.load_default(size=px)

    ink.text((margin, 9), title, font=font(23), fill="#eff4ef")
    for j, (label, lines) in enumerate(columns):
        ox = margin + j * (w + margin)
        ink.text((ox, 44), label, font=font(17), fill="white")
        pane = pixels.copy()
        pen = ImageDraw.Draw(pane)
        for line, name, color in lines:
            a, b = (np.array(line) - lo + 0.5) * [w / size[0], h / size[1]]
            pen.line([tuple(a), tuple(b)], fill=color, width=2)
            if name:
                pen.text(
                    tuple((a + b) / 2 + [3, -4]),
                    name,
                    fill=color,
                    stroke_width=2,
                    stroke_fill="#132323",
                    font=font(17),
                )
        paper.paste(pane, (ox, 68))
    ink.text((margin, h + 82), caption, font=font(16), fill="#e2ebe6")
    paper.save(path)


def manchester():
    fixture = read(EXAMPLE / "source.json")
    s = read(Path("data/scenes") / fixture["scene"]["id"] / "latest.json")
    o = next(r for r in s["objects"] if r["id"] == fixture["object"]["id"])
    photo = network.read_source(Path("data/scenes") / s["id"], s)
    roof = Polygon(o["ring"])
    g = network.grid(s)[1]
    cache = HISTORY / "imagery"
    detail = roof_fold_detail.registered_detail(s, photo, roof, g, cache)
    if not detail:
        raise ValueError("Finer source unavailable")
    packet = REVIEWS / s["id"] / (o["id"] + ".json")
    _, seams, _, _ = read_review(packet, s, o, roof)
    truth = [(np.asarray(r["points"]) * g).tolist() for r in seams]
    results = {}
    panels = [("Registered aerial", [])]
    previously = read(PREVIOUS / "255a.json")
    if previously["sourceSha256"] != s["image_sha256"] or previously["detail"] != detail[3]:
        raise ValueError("Unregistered Manchester inputs")
    for stage, flag in (("before", False), ("after", True)):
        tr = base.scene_prediction(s, o, photo, junctions=flag, endpoints=False, detail_cache=cache)
        drawing = compose(s, o, photo, tr)
        actual = drawing["lines"] if drawing["strategy"] == "augmented" else tr["lines"]
        au, ps = marks(actual, tr)
        if stage == "before" and ps != previously["after"]["possible"]:
            raise ValueError("Manchester baseline changed")
        matches = {
            seams[i]["id"]: (au + ps)[j]["id"]
            for i, j in line_match_pairs(
                truth, [(np.array(r["points"]) * g).tolist() for r in au + ps]
            )
        }
        results[stage] = dict(
            typed=au, possible=ps, matches=matches, firstTwo=drawing["reviewQueue"]
        )
        highlight = {matches.get("middle-west-return")}
        if stage == "before":
            highlight = {r["id"] for r in ps} - set(matches.values())
        factor = detail[2]
        offset = (0.5 - detail[1]) * factor - 0.5
        panels.append(
            (
                "Previous suggestions" if stage == "before" else "New suggestions",
                [
                    (
                        (np.array(r["points"]) * factor + offset).tolist(),
                        "",
                        "#ffad63" if r["id"] in highlight else "#9ee5e4",
                    )
                    for r in ps
                ],
            )
        )
    from shapely.affinity import affine_transform

    # Display the identical independently registered higher-resolution chip in each panel.
    panel(
        OUT / "255a.png",
        detail[0],
        affine_transform(roof, [factor, 0, 0, factor, *offset]),
        panels,
        "255A Manchester Road",
        "Orange marks the middle-west suggestion. All six locations still need human fold classification.",
    )
    atomic_json(
        OUT / "255a.json",
        dict(
            scene=s["id"],
            object=o["id"],
            sourceSha256=s["image_sha256"],
            fieldworkItem=FIELDWORK,
            detail=detail[3],
            assistedReferenceSha256=hashlib.sha256(packet.read_bytes()).hexdigest(),
            referenceType="AI-assisted unclassified seams",
            referenceSeams=seams,
            **results,
        ),
    )
    print("Manchester matched", [(k, len(v["matches"])) for k, v in results.items()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("local", "heldout"))
    parser.add_argument("--heldout-out", type=Path, default=OUT)
    args = parser.parse_args()
    stage = args.stage
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "local":
        local()
        manchester()
    else:
        heldout(args.heldout_out)
