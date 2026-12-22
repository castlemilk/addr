"""Compare frozen valley weights on new roofs, sealing drawings before opening the later flight."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_gable_abutments as old
from . import gable_survey_checks as gables
from . import reserve_gable_valley_roofs as panel
from . import survey_valley_continuity as surface
from . import verify_gable_valley_roofs as reference
from .prepare_parallel_folds import compressed, saved

PREDICTIONS = panel.OUT / "drawings.json.gz"
SEAL = panel.OUT / "prediction-seal.json"
TIERS = old.archive.TIERS
VERSIONS = old.VERSIONS
RESULT = panel.OUT / "per-roof.json.gz"
TABLES = panel.OUT / "results.json"


def predict(uid):
    cv2.setNumThreads(1)
    im, roof, g, bounds, native = panel.inputs(uid)
    xyz = old.bench.raw.points(uid, bounds, g, register=panel.EARLY)
    history = old.bench.cases.surface("older", bounds, roof, g)
    v23 = old.model.earlier
    initial = v23.parent.parent.parent.predict(im, roof, g, history)
    verified = v23.parent.parent.apply(initial, roof, g, xyz, im)
    spanned = v23.parent.apply(im, roof, g, verified, xyz)
    earlier = v23.apply(im, roof, g, spanned, xyz, native)
    graphs = old.drawings(im, roof, g, base=earlier, xyz=xyz, original=native)

    def layers(tier):
        values = {}
        for name, graph in graphs.items():
            layer = graph if tier == "automatic" else graph["reviewCrests"]
            values[name] = {
                k: layer.get(k, []) for k in ("lines", "gableAbutments", "gableEndEdits")
            }
        return values

    return dict(id=uid, g=g, earlierPoints=len(xyz), **{tier: layers(tier) for tier in TIERS})


def seal(workers):
    card, rows = panel.roster()
    identity = dict(
        roster=panel.src.digest(panel.MANIFEST),
        early=panel.src.digest(panel.EARLY),
        earlier=card["earlierWeights"],
        newer=card["editedWeights"],
        correction=card["gableCheck"],
    )
    if SEAL.exists():
        record = old.bench.read(SEAL)
        if record != {**identity, "drawings": panel.src.digest(PREDICTIONS)}:
            raise ValueError("Frozen inputs or drawings changed")
        return
    with ProcessPoolExecutor(workers) as pool:
        graphs = list(pool.map(predict, sorted(rows), chunksize=2))
    if not all(v["earlierPoints"] > 0 for v in graphs):
        print("Some earlier surveys contain no building-class points", flush=True)
    compressed(PREDICTIONS, graphs)
    atomic_json(SEAL, {**identity, "drawings": panel.src.digest(PREDICTIONS)})
    print(len(graphs), "roofs, four automatic and four review drawings each, frozen", flush=True)


def contact_sheets():
    path = panel.WORK / "photos"
    path.mkdir(parents=True, exist_ok=True)
    rows = panel.roster()[1]
    for group in panel.COUNTS:
        ids = sorted(uid for uid, r in rows.items() if r["stratum"] == group)
        for offset in range(0, len(ids), 12):
            page = Image.new("RGB", (4 * 250, 3 * 266), "#f4f4f1")
            draw = ImageDraw.Draw(page)
            for i, uid in enumerate(ids[offset : offset + 12]):
                original = panel.inputs(uid)[-1]
                x, y = (i % 4) * 250, (i // 4) * 266
                page.paste(original.resize((240, 240), Image.Resampling.LANCZOS), (x + 5, y + 3))
                draw.text((x + 6, y + 246), uid, fill="black")
            page.save(path / f"{group}-{offset // 12 + 1}.jpg", quality=91)
    print("Clean aerial sheets ready", flush=True)


@cache
def datasets():
    return [{r["id"]: r for r in saved(file)} for file in (PREDICTIONS, reference.REFERENCES)]


def score_roof(uid, *, continuous=False):
    d, r = (v[uid] for v in datasets())
    dims = panel.roster()[1][uid]
    g = d["g"]
    if r["g"] != g:
        raise ValueError("Incompatible reference frame")
    cloud = old.bench.later.points(uid, dims["bounds"], g, register=panel.LATE)
    judge = reference.survey.Judge(cloud, g)
    joins = [j for j in r["physicalJoins"] if j["verified"]]
    refs = r["refs"]
    indices = list(range(len(refs["valley"])))
    decisions = []
    if continuous:
        judge = surface.Judge(cloud, g, joins)
        decisions = [judge.verify(p) for p in refs["valley"]]
        indices = [i for i, v in enumerate(decisions) if v["accepted"]]
        refs = {**refs, "valley": [refs["valley"][i] for i in indices]}
    out = dict(
        id=uid,
        area=dims["tile"],
        stratum=dims["stratum"],
        confirmedJoins=len(joins),
        referenceValleys=len(refs["valley"]),
        laterPoints=r["laterReturns"],
        earlierPoints=d["earlierPoints"],
    )
    out["valleyReferenceChecks"] = decisions
    for tier in TIERS:
        results = {}
        for v in VERSIONS:
            layer = d[tier][v]
            lines = layer["lines"]
            score = old.bench.measure(refs, lines, g, judge.classify)
            ridges = [np.asarray(row["points"]) * g for row in lines if row["kind"] == "ridge"]
            total = old.bench.coverage(np.asarray(refs["ridge"]) * g, ridges)
            score["ridge"]["drawnM"] = total["proposed"]["totalM"]
            score["ridge"]["referenceM"] = total["human"]["totalM"]
            by_kind = [r for r in lines if r["kind"] == "valley"]
            labelled = (np.asarray(refs["valley"]) * g).tolist()
            proposed = [(np.asarray(row["points"]) * g).tolist() for row in by_kind]
            pairs = old.bench.scoring.line_match_pairs(labelled, proposed)
            already = {i for _, i in pairs}
            hits = []
            for i, row in enumerate(by_kind):
                at = [
                    j
                    for j, join in enumerate(joins)
                    if gables.on_join(row["points"], join["edge"], g)
                ]
                if not at:
                    continue
                classification = int(judge.classify([row["points"]])[0])
                false = i not in already and classification != 3
                if (
                    false
                    and classification < 0
                    and not old.bench.scoring.line_match_pairs(labelled, [proposed[i]])
                ):
                    score["valley"]["false"] += 1
                    score["valley"]["unsupported"] -= 1
                hits.append(
                    dict(id=row["id"], interfaces=at, profile=classification, confirmedFalse=false)
                )
            score["atJoin"] = hits
            score["matchedValleyIds"] = [indices[i] for i, _ in pairs]
            score["ridgeHash"] = old.archive.drawing_hash(
                [r for r in lines if r["kind"] == "ridge"]
            )
            score["gableMarks"] = len(layer["gableAbutments"])
            results[v] = score
        out[tier] = results
    return out


def summary(rows):
    out = dict(
        roofs=len(rows),
        areas=len({r["area"] for r in rows}),
        joins=sum(r["confirmedJoins"] for r in rows),
    )
    for tier in TIERS:
        versions = {}
        for v in VERSIONS:
            cells = [r[tier][v] for r in rows]
            values = {
                k: sum(c["valley"][k] for c in cells)
                for k in (
                    "drawn",
                    "reference",
                    "matched",
                    "missed",
                    "false",
                    "unsupported",
                    "duplicate",
                    "otherSupported",
                )
            }
            for k in ("referenceM", "continuousM", "drawnM"):
                values["ridge" + k[0].upper() + k[1:]] = round(sum(c["ridge"][k] for c in cells), 4)
            values["valleyCoveredM"] = round(sum(c["valley"]["continuousM"] for c in cells), 4)
            values["falseAtGable"] = sum(h["confirmedFalse"] for c in cells for h in c["atJoin"])
            values["gableMarks"] = sum(c["gableMarks"] for c in cells)
            versions[v] = values
        out[tier] = versions
        actual = [(r[tier]["v23.1"], r[tier]["v24.1"]) for r in rows]
        out[tier + "Change"] = dict(
            changedRidgeDrawings=sum(a["ridgeHash"] != b["ridgeHash"] for a, b in actual),
            gainedReferenceValleys=sum(
                len(set(b["matchedValleyIds"]) - set(a["matchedValleyIds"])) for a, b in actual
            ),
            lostReferenceValleys=sum(
                len(set(a["matchedValleyIds"]) - set(b["matchedValleyIds"])) for a, b in actual
            ),
            gainRoofs=[
                r["id"]
                for r in rows
                if r[tier]["v24.1"]["valley"]["missed"] < r[tier]["v23.1"]["valley"]["missed"]
            ],
            extraFalseRoofs=[
                r["id"]
                for r in rows
                if r[tier]["v24.1"]["valley"]["false"] > r[tier]["v23.1"]["valley"]["false"]
            ],
        )
    return out


def panels(rows):
    groups = dict(
        all=rows,
        gables=[r for r in rows if r["confirmedJoins"]],
        realValleys=[r for r in rows if r["referenceValleys"]],
        mixed=[r for r in rows if r["confirmedJoins"] and r["referenceValleys"]],
        other=[r for r in rows if not r["confirmedJoins"] and not r["referenceValleys"]],
    )
    return {k: summary(rs) for k, rs in groups.items()}


def score(workers):
    seal(workers)
    reference.freeze(workers)
    ids = sorted(panel.roster()[1])
    with ProcessPoolExecutor(workers) as pool:
        initial = list(pool.map(score_roof, ids, chunksize=2))
        rows = list(pool.map(partial(score_roof, continuous=True), ids, chunksize=2))
    compressed(RESULT, rows)
    atomic_json(
        TABLES,
        dict(
            drawings=panel.src.digest(SEAL),
            references=panel.src.digest(reference.REGISTER),
            perRoof=panel.src.digest(RESULT),
            continuityCheck=panel.src.digest(surface.__file__),
            sets=panels(rows),
            profileOnly=panels(initial),
        ),
    )
    print("Measured all", len(rows), "roofs on the same later-flight references", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("photos", "seal", "references", "score"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "photos":
        contact_sheets()
    elif args.stage == "seal":
        seal(args.workers)
    elif args.stage == "references":
        reference.freeze(args.workers)
    else:
        score(args.workers)
