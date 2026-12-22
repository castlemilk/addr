"""Freeze model drawings before examining any signed local lines or held-out survey answers."""

import argparse
import csv
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import evaluate_valleys as signed
from .. import scene_roof_network as scenes
from .. import valley_endpoint_choice as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..query_roof_line_field import trace
from ..query_small_eaves import blind
from ..roof_skeleton_events import bounded_solver
from . import bench_endpoint_choice as batch
from . import bench_pitch_junctions as old
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from . import review_pitch_junctions as local
from .endpoint_choice_data import OUT, WORK
from .fit_endpoint_choice import get_ranked
from .heldout_valley_roofs import surveyed_valleys
from .pitch_junction_data import wing_valleys
from .prepare_roof_crests import surveyed_crests
from .report_shadow_valleys import board
from .small_eave_returns import digest, read, write
from .valley_span_metrics import measure

STAGES = ("beforeAuto", "afterAuto", "beforeReview", "afterReview")
COLORS = {"ridge": "#84ed91", "valley": "#fd9cef", "hip": "#70dafa"}


@lru_cache(maxsize=12)
def feature_seal(group):
    s = read(OUT / (group + "-features.json"))
    card = read(model.CARD)
    assert s["encoder"] == card["encoder"] and s["pairs"] == card["pairs"]
    return s["items"]


def draw_roof(job):
    group, row = job
    uid = row["id"]
    f = batch.destination("features", group, uid, "npz")
    assert digest(f) == feature_seal(group)[uid]
    p = batch.parent(job)
    ranked = get_ranked(group, row, p)
    lines, suggestions = model.drawing(
        p["lines"], p["review"], ranked, row["g"], read(model.CARD)["policy"], review=True
    )
    return uid, dict(
        lines=lines, review=suggestions, photo=p["photo"], eave=p["eave"], features=digest(f)
    )


def save(group, drawing):
    path = WORK / (group + "-predictions.json")
    write(path, drawing)
    seal = dict(
        model=digest(model.CARD), parent=digest(model.previous.CARD), predictions=digest(path)
    )
    if group != "mooroolbark":
        seal["inputs"] = digest(aerial.WORK / group / "inputs.json")
    write(OUT / (group + "-seal.json"), seal)


def local_draw():
    base = read(bench.LOCAL)
    prior = read(local.LOCAL)
    assert digest(local.LOCAL) == read(old.OUT / "mooroolbark-verified-seal.json")["predictions"]
    result = {}
    for case in read(signed.HUMANS)["cases"]:
        uid = case["modelObject"]
        d = Path("data/scenes") / case["scene"]
        scene = read(d / "latest.json")
        orig = base[uid]
        assert (
            scene["model_signature"] == case["signature"]
            and orig["source"] == scene["image_sha256"] == prior[uid]["source"]
        )
        photo = scenes.read_source(d, scene)
        obj = next(o for o in scene["objects"] if o["id"] == uid)
        shape = orig["outline"] or orig["eave"]
        roof = Polygon(shape["ring"], shape.get("holes") or [])
        optics = {}
        g = scenes.grid(scene)[1]
        if orig["eave"].get("zoom"):
            with bounded_solver():
                _, meta = blind(
                    Path("."),
                    scene,
                    photo,
                    Polygon(obj["ring"], obj.get("holes") or []),
                    g,
                    stepped=True,
                    optics=optics,
                )
            assert meta.get("tiles") == orig["eave"].get("tiles")
        candidates = []
        network = trace(
            photo,
            roof,
            g,
            optics,
            orig["lines"],
            endpoint_choice=True,
            review=True,
            audit=candidates,
        )
        assert network["version"] == model.VERSION
        file = batch.destination("local-candidates", "mooroolbark", uid)
        write(file, candidates)
        result[uid] = dict(
            lines=[q for q in network["lines"] if not q.get("reviewOnly")],
            review=[q for q in network["lines"] if q.get("reviewOnly")],
            source=scene["image_sha256"],
            candidates=digest(file),
        )
    save("mooroolbark", result)


def verify_registration():
    _, _, _, card = model.settings()
    assert card["training"] == digest(OUT / "training.json")
    assert card["selectorFit"] == digest(OUT / "selector.json")
    assert card["development"] == digest(OUT / "fit-splits.json") and card["enrollment"] == digest(
        OUT / "enrollment.json"
    )
    for key, name in (
        ("encoder", "encoder.onnx"),
        ("pairs", "pairs.onnx"),
        ("selector", "selector.npz"),
    ):
        if card[key] != digest(WORK / name):
            raise ValueError("Evaluation and live drawing use different " + key + " weights")


def draw():
    verify_registration()
    # All ranks and drawings are produced with no reads of the evaluation answers.
    for group in [*batch.fresh(), *old.fresh(), *bench.FRESH]:
        save(group, dict(bench.parallel(draw_roof, bench.jobs([group]))))
        print("Sealed", group, flush=True)
    local_draw()


@lru_cache(maxsize=12)
def sealed(group):
    path = WORK / (group + "-predictions.json")
    s = read(OUT / (group + "-seal.json"))
    assert (
        s["model"] == digest(model.CARD)
        and s["parent"] == digest(model.previous.CARD)
        and s["predictions"] == digest(path)
    )
    if group != "mooroolbark":
        assert s["inputs"] == digest(aerial.WORK / group / "inputs.json")
    return read(path)


@lru_cache(maxsize=3)
def new_mesh(tile):
    src = read(OUT / "test-sources.json")[tile]
    d = Path(src["folder"])
    receipt = read(d / "survey-partitions.json")
    f = d / (tile + ".roofs.json")
    assert receipt["source"] == src["survey"]["sha256"] and receipt["partitions"][tile] == digest(f)
    return dict(read(f))


def refs(group, row, answer):
    if group not in batch.fresh():
        return old.refs(group, row, answer)
    tri = surveyed_crests(np.asarray(new_mesh(row["tile"])[row["id"]]))
    g = row["g"]
    return dict(
        valley=(np.asarray(answer["valleys"]) * g).tolist(),
        **{
            k: (
                np.asarray(tri[k]).reshape(-1, 2, 2) * [1, -1]
                + np.asarray(answer["pixelOrigin"]) * g
            ).tolist()
            for k in ("hip", "ridge")
        },
    )


def combos(b, a):
    return dict(
        beforeAuto=b["lines"],
        afterAuto=a["lines"],
        beforeReview=b["lines"] + b["review"],
        afterReview=a["lines"] + a["review"],
    )


def totals(rows):
    return {
        s: {k: bench.accumulated(r[s][k] for r in rows) for k in model.field.KINDS} for s in STAGES
    }


def local_grade():
    new = sealed("mooroolbark")
    prior = read(local.LOCAL)
    cases = []
    long = None
    for r, scene, obj, _, complete, photo in signed.human_cases(Path("data")):
        uid = obj["id"]
        frame = np.asarray(scene["pixel_to_meters"])
        edit = next(
            o
            for o in read(Path("data/scenes") / scene["id"] / "review.json")["objects"]
            if o["id"] == r["reviewObject"]
        )["roof_line_edits"]
        marks = signed.reviewed_segments(edit)
        a, b = new[uid], prior[uid]
        assert a["source"] == b["source"] == scene["image_sha256"]
        drawings = combos(b, a)
        scores = {s: local.local_score(marks, q, frame, complete) for s, q in drawings.items()}
        cases.append(
            dict(
                id=uid, title=scene["title"], complete=complete, signed=r["reviewSha256"], **scores
            )
        )
        if uid != local.LONG_ROOF:
            continue
        path = batch.destination("local-candidates", "mooroolbark", uid)
        assert digest(path) == a["candidates"]
        pool = read(path)
        long = local.long_ridge(marks, b["lines"], a, pool, frame)
        long["previousReview"] = local.long_ridge(marks, b["lines"], b, [], frame)["withReview"]
        inv = np.linalg.inv(np.c_[frame, [0, 0, 1]])
        shape = read(bench.LOCAL)[uid]
        eave = Polygon((shape["outline"] or shape["eave"])["ring"])
        lo, hi = np.asarray(eave.bounds).reshape(2, 2)
        box = tuple(np.rint(np.r_[lo - 5, hi + 5]).astype(int))
        human = [
            (((np.c_[v, [1, 1]] @ inv)[:, :2]).tolist(), COLORS[k]) for k, v in marks if k in COLORS
        ]

        def colored(lines):
            return [
                (line["points"], "#ffc461" if line.get("reviewOnly") else COLORS[line["kind"]])
                for line in lines
                if line["kind"] in COLORS
            ]

        def world(lines, transform=frame):
            return [
                {**line, "points": (np.c_[line["points"], [1, 1]] @ transform).tolist()}
                for line in lines
                if line["kind"] == "valley"
            ]

        ref = [p for role, p in marks if role == "valley"]
        older_hits = dict(
            line_match_pairs(ref, [line["points"] for line in world(b["lines"] + b["review"])])
        )
        current_hits = dict(
            line_match_pairs(ref, [line["points"] for line in world(a["lines"] + a["review"])])
        )
        ranked = world(pool)
        losses = []
        for i in sorted(set(older_hits) - set(current_hits)):
            matches = old.near(ref[i], ranked, 1)
            best = max((ranked[j] for j in matches), key=lambda rr: rr["score"], default=None)
            losses.append(
                dict(
                    mark=i,
                    markedM=float(np.linalg.norm(np.diff(ref[i], axis=0))),
                    matchingCandidates=len(matches),
                    bestScore=best["score"] if best else None,
                    cornerToJunctionGapM=best["supportM"] if best else None,
                )
            )
        long["lostReviewValleys"] = losses
        board(
            OUT / "7-greenville.jpg",
            [
                ("Signed roof lines", photo, box, human, "Valleys in pink and ridges in green"),
                (
                    "Previous review",
                    photo,
                    box,
                    colored(b["lines"] + b["review"]),
                    "Gold marks the fourth valley",
                ),
                (
                    "New review",
                    photo,
                    box,
                    colored(a["lines"] + a["review"]),
                    "Three of the four marked valleys",
                ),
                (
                    "Ridge candidate",
                    photo,
                    box,
                    [(long["closest"]["points"], "#f5b24b")]
                    + [
                        (line["points"], "#74daff")
                        for line in b["lines"]
                        if line.get("id")
                        in {q["id"] for q in long["closest"]["crossings"] if q["blocks"]}
                    ],
                    "Gold crosses the end of the blue hip",
                ),
            ],
            "7 Greenville Street. The fourth panel shows a rejected candidate. The survey and signed lines were held out of training.",
        )
    write(OUT / "mooroolbark-results.json", dict(cases=cases, total=totals(cases), longRidge=long))


def enroll_audit():
    splits = read(OUT / "fit-splits.json")
    dev = [set(splits[k]) for k in ("gradient", "validation", "ranker")]
    cal = {r["id"] for _, r in bench.jobs(["calibrate"])}
    fresh = {r["id"] for _, r in bench.jobs(batch.fresh())}
    earlier = {r["id"] for _, r in bench.jobs([*old.fresh(), *bench.FRESH])}
    sets = [*dev, cal, fresh, earlier]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1 :])
    check = read(OUT / "enrollment.json")["groups"]
    for g in batch.fresh():
        assert (
            digest(aerial.WORK / g / "answers.json") == check[g]["answers"]
            and digest(aerial.WORK / g / "inputs.json") == check[g]["inputs"]
        )
    write(
        OUT / "split-audit.json",
        dict(
            gradient=len(dev[0]),
            validation=len(dev[1]),
            ranker=len(dev[2]),
            calibration=len(cal),
            fresh=len(fresh),
            priorEvaluation=len(earlier),
            sharedBuildings=0,
        ),
    )


def survey_grade(groups, name):
    rows = []
    for group in groups:
        folder = aerial.WORK / group
        keyed = read(folder / "answers.json")
        pred = sealed(group)
        for _, r in bench.jobs([group]):
            uid = r["id"]
            p = batch.parent((group, r))
            a = pred[uid]
            assert p["eave"] == a["eave"] and p["photo"] == a["photo"] == r["photo"]
            ref = refs(group, r, keyed[uid])
            draws = combos(p, a)
            measured = {s: bench.scored(ref, lines, r["g"]) for s, lines in draws.items()}
            rows.append(
                dict(
                    id=uid,
                    group=group,
                    shape=keyed[uid]["group"],
                    beforeHints=len(p["review"]),
                    afterHints=len(a["review"]),
                    **measured,
                )
            )
    retry = {p.stem for p in (WORK / "geometry-retries").glob("*.json")}
    report = dict(
        roofs=len(rows),
        total=totals(rows),
        byArea={g: totals([r for r in rows if r["group"] == g]) for g in groups},
        byShape={
            k: totals([r for r in rows if r["shape"] == k]) for k in ("valley", "step", "control")
        },
        suggestions={k: sum(r[k] for r in rows) for k in ("beforeHints", "afterHints")},
    )
    if any(r["id"] in retry for r in rows):
        report["withoutTopologyRetry"] = totals([r for r in rows if r["id"] not in retry])
        report["retry"] = [read(f) for f in (WORK / "geometry-retries").glob("*.json")]
    write(OUT / (name + "-results.json"), report)
    write(WORK / (name + "-scores.json"), rows)
    print(name, len(rows), {s: report["total"][s]["valley"] for s in STAGES}, flush=True)
    return rows


def diagnostic():
    # Track original identities, since a replacement that still misses a target is not a recovery.
    cases = read(old.OUT / "verified-original-85.json")
    results = []
    for group in bench.FRESH:
        wanted = {}
        for case in cases:
            if case["group"] == group:
                wanted.setdefault(case["id"], []).append(case)
        ans = read(aerial.WORK / group / "answers.json")
        for _, row in bench.jobs([group]):
            uid = row["id"]
            g = row["g"]
            if uid not in wanted:
                continue
            ref = refs(group, row, ans[uid])["valley"]
            a = sealed(group)[uid]
            b = batch.parent((group, row))
            ranked = get_ranked(group, row, b)
            scored = {
                s: dict(line_match_pairs(ref, old.metric_lines(q, "valley", g)))
                for s, q in combos(b, a).items()
            }
            proposals = [q for q in ranked if q["kind"] == "valley"]
            for c in wanted[uid]:
                i = c["mark"]
                possible = old.near(ref[i], proposals, g)
                top = max((proposals[j]["score"] for j in possible), default=0)
                results.append(
                    {
                        **c,
                        "afterGeometry": bool(possible),
                        "bestValleyScore": top,
                        **{s: i in v for s, v in scored.items()},
                    }
                )
    assert len(results) == 85
    write(
        OUT / "original-85.json",
        dict(
            totals={
                k: sum(bool(r[k]) for r in results)
                for k in ("hasGeometry", "afterGeometry", *STAGES)
            },
            cases=results,
        ),
    )
    c = Counter()
    for group in old.fresh():
        ans = read(aerial.WORK / group / "answers.json")
        for _, row in bench.jobs([group]):
            uid = row["id"]
            g = row["g"]
            base = batch.parent((group, row))
            a = sealed(group)[uid]
            ref = refs(group, row, ans[uid])["valley"]
            before_hits = dict(
                line_match_pairs(ref, old.metric_lines(base["lines"] + base["review"], "valley", g))
            )
            auto_n = sum(q["kind"] == "valley" for q in base["lines"])
            before = [q for q in base["review"] if q["kind"] == "valley"]
            after = [q for q in a["lines"] + a["review"] if q["kind"] == "valley"]
            aft_pts = old.metric_lines(after, "valley", g)
            after_hits = dict(line_match_pairs(ref, aft_pts))
            for idx, line in enumerate(before, auto_n):
                target = next((i for i, j in before_hits.items() if j == idx), None)
                if target is not None:
                    c["priorCorrect"] += 1
                    c["correctTargetStillFound"] += target in after_hits
                else:
                    c["priorFalse"] += 1
                    seg = (np.asarray(line["points"]) * g).tolist()
                    c["identicalFalseLineRetained"] += any(
                        model.line_key(q["points"], g) == model.line_key(line["points"], g)
                        for q in after
                    )
                    c["similarFalseGeometryRetained"] += bool(line_match_pairs([seg], aft_pts))
    write(OUT / "prior-review-audit.json", dict(c))


def visuals(rows):
    # Select visual examples only after scoring, and retain the complete per-roof results.
    def delta(r):
        return r["afterAuto"]["valley"]["coveredM"] - r["beforeAuto"]["valley"]["coveredM"]

    for label, example in (
        ("fresh-gain", max(rows, key=delta)),
        (
            "fresh-loss",
            max(
                rows,
                key=lambda r: (
                    r["afterAuto"]["valley"]["false"] - r["beforeAuto"]["valley"]["false"],
                    -delta(r),
                ),
            ),
        ),
    ):
        group, uid = example["group"], example["id"]
        folder = aerial.WORK / group
        row = next(r for _, r in bench.jobs([group]) if r["id"] == uid)
        im, _ = aerial.photographs(folder, row)
        g = row["g"]
        p = batch.parent((group, row))
        a = sealed(group)[uid]
        ans = read(folder / "answers.json")[uid]
        ref = refs(group, row, ans)["valley"]
        bound = batch.shell(read(folder / "graphs" / (uid + ".json"))).bounds
        lo, hi = np.array(bound).reshape(2, 2)
        box = tuple(np.rint(np.r_[lo - 5, hi + 5]).astype(int))

        def display(q):
            return [(line["points"], COLORS["valley"]) for line in q if line["kind"] == "valley"]

        def caption(stage, record=example):
            score = record[stage]["valley"]
            return f"{score['coveredM']:.1f} m covered, {score['false']} false"

        board(
            OUT / (label + ".jpg"),
            [
                ("Original aerial", im, box, [], "Swissimage 10 cm orthophoto"),
                (
                    "Surveyed valleys",
                    im,
                    box,
                    [(np.asarray(seg) / g, "#88eed7") for seg in ref],
                    f"{len(ref)} surveyed valleys",
                ),
                ("Previous automatic", im, box, display(p["lines"]), caption("beforeAuto")),
                ("New automatic", im, box, display(a["lines"]), caption("afterAuto")),
            ],
            group.removeprefix("choice-test-").title()
            + "  ·  "
            + uid
            + "  ·  Source: Swiss Federal Office of Topography swisstopo",
        )


def training_pitches():
    fit = set(read(OUT / "fit-splits.json")["gradient"])
    joins = {}
    for tile, r in read(old.OUT / "development.json").items():
        path = old.WORK / (tile + "-spans.json")
        assert digest(path) == r["spans"]
        joins.update({case["id"]: case["smallJoins"] for case in read(path) if case["id"] in fit})
    for case in read(WORK / "mined.json"):
        uid = case["id"]
        if uid in fit and uid not in joins:
            triangles = np.asarray(bench.mesh(case["tile"])[uid])
            valleys = surveyed_valleys(triangles)
            joins[uid] = sum(wing_valleys(triangles, valleys)) if valleys else 0
    for tile, src in read(OUT / "train-sources.json").items():
        data = Path(src["folder"])
        mesh = data / (tile + ".roofs.json")
        assert digest(mesh) == read(data / "survey-partitions.json")["partitions"][tile]
        for uid, triangles in read(mesh):
            if uid not in fit:
                continue
            triangles = np.asarray(triangles)
            valleys = surveyed_valleys(triangles)
            joins[uid] = sum(wing_valleys(triangles, valleys)) if valleys else 0
    assert set(joins) == fit
    write(
        OUT / "training-small-pitches.json",
        dict(
            gradientRoofs=len(fit),
            smallPitchRoofs=sum(n > 0 for n in joins.values()),
            smallPitchValleys=int(sum(joins.values())),
        ),
    )


def small_pitches():
    scores = {s: Counter() for s in STAGES}
    for group in batch.fresh():
        ans = read(aerial.WORK / group / "answers.json")
        for _, row in bench.jobs([group]):
            uid = row["id"]
            g = row["g"]
            truth = refs(group, row, ans[uid])["valley"]
            tri = np.asarray(new_mesh(row["tile"])[uid])
            v = surveyed_valleys(tri)
            np.testing.assert_allclose(
                np.asarray(v).reshape(-1, 2, 2) * [1, -1] + np.asarray(ans[uid]["pixelOrigin"]) * g,
                np.asarray(truth).reshape(-1, 2, 2),
                atol=1e-7,
            )
            index = {i for i, is_wing in enumerate(wing_valleys(tri, v)) if is_wing} if v else set()
            if not index:
                continue
            b = batch.parent((group, row))
            a = sealed(group)[uid]
            for stage, lines in combos(b, a).items():
                observed = old.metric_lines(lines, "valley", g)
                m = measure(truth, observed)
                matched = len(index.intersection(m["matches"]))
                wm = measure([truth[i] for i in sorted(index)], observed)
                scores[stage].update(
                    roofs=1,
                    marked=len(index),
                    missed=len(index) - matched,
                    full=len(index.intersection(m["whole"])),
                    markedM=wm["markedM"],
                    coveredM=wm["coveredM"],
                    wholeRoofFalse=len(observed) - len(m["matches"]),
                )
    write(
        OUT / "fresh-small-pitches.json",
        {s: {k: round(n, 4) for k, n in v.items()} for s, v in scores.items()},
    )


def grade():
    verify_registration()
    for g in [*batch.fresh(), *old.fresh(), *bench.FRESH, "mooroolbark"]:
        sealed(g)
    enroll_audit()
    rows = survey_grade(batch.fresh(), "fresh")
    repeated = survey_grade(old.fresh(), "previous-208")
    previous = survey_grade(bench.FRESH, "previous-201")
    diagnostic()
    training_pitches()
    small_pitches()
    local_grade()
    visuals(rows)
    export_roofs(rows, repeated, previous)


def export_roofs(rows, repeated, previous):
    metrics = ("marked", "missed", "false", "unresolved", "full", "coveredM", "markedM")
    with (OUT / "roof-results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["cohort", "group", "roof", "shape", "reference", "drawing", "role", *metrics]
        )
        for cohort, items in (
            ("fresh", rows),
            ("previous208", repeated),
            ("previous201", previous),
            ("mooroolbark", read(OUT / "mooroolbark-results.json")["cases"]),
        ):
            for r in items:
                reference = (
                    ("signed complete" if r["complete"] else "signed partial")
                    if "complete" in r
                    else "survey"
                )
                for stage in STAGES:
                    for role in model.field.KINDS:
                        m = r[stage][role]
                        writer.writerow(
                            [
                                cohort,
                                r.get("group", r.get("title", "")),
                                r["id"],
                                r.get("shape", ""),
                                reference,
                                stage,
                                role,
                                *[m.get(key, "") for key in metrics],
                            ]
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("draw", "grade"))
    {"draw": draw, "grade": grade}[parser.parse_args().stage]()
    sys.stdout.flush()
    if sys.platform == "darwin":
        os._exit(0)
