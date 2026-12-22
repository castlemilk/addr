"""Freeze the valley quality model across an additional group before scoring the labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

from .. import roof_valley_face_quality as model
from ..scene_training import atomic_json
from . import evaluate_valley_face_cuts as before
from . import valley_quality_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
NEW = "v39.1 aerial"
VERSIONS = (*before.VERSIONS, NEW)
PANELS = (*before.PANELS, roster.PANEL)


def jobs():
    return before.tasks() + [(roster.PANEL, t) for t in roster.TILES]


@contextmanager
def context(area):
    if area == roster.PANEL:
        with roster.configuration(), roster.first.context(roster.first.PANEL) as a:
            yield a
    else:
        with roster.first.context(area) as a:
            yield a


def draw(job):
    area, t = job
    extra = area == roster.PANEL
    if extra:
        p = saved(WORK / f"new-parents-{t}.json.gz")
        if p["checkpoint"] != model.DIGEST(model.parent.parent.CARD):
            raise ValueError("Wrong parent model on new tiles")
        rows = {r["id"]: r for r in p["rows"]}
    else:
        rows = {r["id"]: r for r in saved(before.WORK / f"sealed-{area}-{t}.json.gz")}
    records = []
    with context(area) as key:
        for uid, im, roof, g in roster.first.roster.frames(key, t):
            r = rows[uid]
            if before.first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Different roof inputs")
            field = model.parent.parent.joined.plane.field_model.infer(im, roof, g)
            if extra:
                earlier, base = r["previous"], r["graph"]
                graph = model.parent.complete(im, roof, g, base, earlier, field)
                layers = {
                    before.OLD: earlier,
                    before.BASE: before.first.old.compact(base),
                    before.NEW: before.first.old.compact(graph),
                }
            else:
                layers = {v: r[v] for v in before.VERSIONS}
                earlier, graph = layers[before.OLD], layers[before.NEW]
            final = model.complete(im, roof, g, field, graph, earlier)
            layers[NEW] = before.first.old.compact(final)
            original = {q["id"]: q for q in graph["lines"]}
            kept = {q["id"]: q for q in final["lines"]}
            if (
                graph["roofFaces"] != final["roofFaces"]
                or graph["apexes"] != final["apexes"]
                or any(original[k] != v for k, v in kept.items())
                or any(q["kind"] != "valley" for q in graph["lines"] if q["id"] not in kept)
            ):
                raise ValueError("Lost geometry or moved a preserved fold")
            records.append(
                dict(
                    panel=area,
                    tile=t,
                    id=uid,
                    g=g,
                    input=r["input"],
                    deferred=final["deferredValleys"],
                    **layers,
                )
            )
    if len(records) != len(rows):
        raise ValueError("Incomplete drawings")
    compressed(
        WORK / f"trial-{area}-{t}.json.gz", dict(weights=model.DIGEST(model.CARD), rows=records)
    )
    print("Drew", area, t, len(records), flush=True)


def signature():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            weights=model.CARD,
            training=OUT / "training.json",
            source=OUT / "source.json",
            roster=OUT / "footprints.json.gz",
            prior=before.OUT / "drawing-seal.json",
            scoring=before.first.__file__,
            spanScoring=before.first.old.metric.__file__,
        ).items()
    }


def seal():
    all_rows = []
    old = {r["id"]: r for r in saved(before.OUT / "drawings.json.gz")}
    for area, t in jobs():
        doc = saved(WORK / f"trial-{area}-{t}.json.gz")
        if doc["weights"] != model.DIGEST(model.CARD):
            raise ValueError("Weights changed before freezing")
        for r in doc["rows"]:
            if area != roster.PANEL and (
                r["input"] != old[r["id"]]["input"]
                or any(r[v] != old[r["id"]][v] for v in before.VERSIONS)
            ):
                raise ValueError("Older comparator changed")
        all_rows.extend(doc["rows"])
    ids = {r["id"] for r in all_rows}
    extra = {r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile}
    doc = json.loads((OUT / "training.json").read_bytes())
    if (
        len(ids) != len(all_rows)
        or extra.intersection(old)
        or ids != set(old) | extra
        or ids & set(doc["trainingIds"] + doc["validationIds"])
    ):
        raise ValueError("Missing, repeated or training roof")
    compressed(OUT / "drawings.json.gz", all_rows)
    atomic_json(
        OUT / "drawing-seal.json",
        dict(**signature(), roofs=len(all_rows), drawings=model.DIGEST(OUT / "drawings.json.gz")),
    )
    print("Sealed", len(all_rows), "drawings", flush=True)


def grade(job):
    area, t = job
    frozen = {r["id"]: r for r in saved(WORK / f"sealed-{area}-{t}.json.gz")}
    with context(area) as a:
        scores = before.first.grade(
            (a, t), frozen=frozen, versions=VERSIONS if area == roster.PANEL else (NEW,)
        )
    return [{**r, "panel": area} for r in scores]


def score():
    spec = json.loads((OUT / "drawing-seal.json").read_bytes())
    if spec != {
        **signature(),
        "roofs": spec["roofs"],
        "drawings": model.DIGEST(OUT / "drawings.json.gz"),
    }:
        raise ValueError("Frozen predictions or source changed")
    parts = {}
    for r in saved(OUT / "drawings.json.gz"):
        parts.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rows in parts.items():
        compressed(WORK / f"sealed-{a}-{t}.json.gz", rows)
    past = {r["id"]: r for r in saved(before.OUT / "scores.json.gz")}
    with ProcessPoolExecutor(7, initializer=before.first.old.run.train.dev.init) as pool:
        rows = [{**past.get(r["id"], {}), **r} for group in pool.map(grade, jobs()) for r in group]
    for r in rows:
        a, b = r[before.NEW], r[NEW]
        if (
            any(a.get(k) != b.get(k) for k in ("ridge", "hip", "faces", "apex"))
            or b["structure"]["withoutTwoFaces"]
        ):
            raise ValueError("Relabelling changed a face, crest or summit")
    compressed(OUT / "scores.json.gz", rows)
    full = {}
    for a in PANELS:
        rs = [r for r in rows if r["panel"] == a]
        full[a] = dict(roofs=len(rs), **{v: before.first.totals(rs, v) for v in VERSIONS})
        full[a]["lostValleys"] = sum(
            len(set(r[before.NEW]["valley"]["matches"]) - set(r[NEW]["valley"]["matches"]))
            for r in rs
        )
    atomic_json(OUT / "comparison.json", full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "seal", "score"))
    p.add_argument("--group", choices=("all", "existing", "additional"), default="all")
    args = p.parse_args()
    if args.stage == "draw":
        with ProcessPoolExecutor(7, initializer=before.first.old.run.train.dev.init) as pool:
            chosen = [
                j
                for j in jobs()
                if args.group == "all" or (j[0] == roster.PANEL) == (args.group == "additional")
            ]
            list(pool.map(draw, chosen))
    elif args.stage == "seal":
        seal()
    else:
        score()
