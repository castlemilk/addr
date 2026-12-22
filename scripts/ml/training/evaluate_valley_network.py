"""Replay the released drawing on source-bound human edits and physically disjoint test roofs."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import scene_roof_network as scene_model
from .. import valley_span_agreement as model
from ..evaluate_valley_review import eave_arrivals
from ..evaluate_valleys import human_cases
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from .continuity_cases import cases
from .evaluate_roof_crests import marks, read
from .fit_valley_network import REPORT, WORK, case_keys
from .measure_line_continuity import metrics
from .prepare_direct_valleys import digest
from .train_line_continuity import REPORT as OLD


def predict_pair(photo, roof, g):
    return model.drawings(photo, roof, g)


def layers(pred):
    return {"automatic": pred, "review": pred["reviewCrests"]}


def old_axes(prior, new):
    aligned = {r["line"] for r in new.get("valleyAlignments", [])}
    prefix = new["lines"][: len(prior["lines"])]
    if (
        new["apexes"] != prior["apexes"]
        or [r["id"] for r in prefix] != [r["id"] for r in prior["lines"]]
        or any(
            x != y
            and not (
                x["id"] in aligned
                and x["kind"] == y["kind"] == "valley"
                and y["source"] == "opticalValleyAlignment"
            )
            for x, y in zip(prior["lines"], prefix, strict=True)
        )
        or any(r["kind"] != "valley" for r in new["lines"][len(prefix) :])
    ):
        raise ValueError("Existing geometry changed outside an identified valley realignment")
    return [r for r in prior["lines"] if r["id"] in aligned]


def valley_score(refs, rows, roof, g, complete, classify, cache):
    counts = metrics(refs, rows, "valley", g, complete, classify, cache)[0]
    measured = np.asarray(refs["valley"]).reshape(-1, 2, 2)
    valleys = [r for r in rows if r["kind"] == "valley"]
    hits = line_match_pairs(
        (measured * g).tolist(), (np.array([r["points"] for r in valleys]) * g).tolist()
    )
    return {
        **{
            k: counts[k]
            for k in (
                "drawn",
                "marked",
                "matched",
                "missed",
                "wrong",
                "unconfirmed",
                "markedM",
                "coveredM",
            )
        },
        **eave_arrivals(measured, valleys, hits, roof.boundary, g),
    }


def score(before, after, refs, roof, g, complete, classify):
    cache, result = {}, {}
    for tier, prior in layers(before).items():
        new = layers(after)[tier]
        old_axes(prior, new)
        result[tier] = {
            stage: valley_score(refs, drawing["lines"], roof, g, complete, classify, cache)
            for stage, drawing in (("before", prior), ("after", new))
        }
    return result


def summed(rows):
    return {
        tier: {
            state: {k: round(sum(r[tier][state][k] for r in rows), 5) for k in rows[0][tier][state]}
            for state in ("before", "after")
        }
        for tier in ("automatic", "review")
    }


def tile(job):
    cv2.setNumThreads(1)
    out = []
    for uid, img, roof, g, refs, classify in cases(job):
        prior, new = predict_pair(img, roof, g)
        place, ident = case_keys(job, [uid])[0]
        out.append(
            dict(
                region=place,
                id=ident,
                **score(prior, new, refs, roof, g, classify is None, classify),
            )
        )
    print(job[0], len(out), flush=True)
    return out


def regional(workers):
    checkpoint = digest(model.REGISTRATION)
    dev = read(WORK / "dev-ids.json")
    used = {tuple(k) for cohort in dev.values() for k in cohort}
    sets = {}
    with ProcessPoolExecutor(workers) as pool:
        for name in ("regression", "additional"):
            old = read(OLD / (name + ".json"))
            path = OLD / (name + "-roofs.json.gz")
            if digest(path) != old["perRoofSha256"]:
                raise ValueError("Historical test cohort changed")
            known = {
                (r["region"], r["id"]): r for r in json.loads(gzip.decompress(path.read_bytes()))
            }
            rows = [r for a in pool.map(tile, old["areas"]) for r in a]
            keys = {(r["region"], r["id"]) for r in rows}
            if keys != set(known) or keys & used or len(keys) != len(rows):
                raise ValueError("Missing or duplicated physical roof or overlap with development")
            used.update(keys)
            for r in rows:
                for tier in ("automatic", "review"):
                    for k, v in r[tier]["before"].items():
                        previous = known[(r["region"], r["id"])][tier]["valley"]["after"]
                        if k in previous and abs(v - previous[k]) > 1e-4:
                            raise ValueError("Earlier valley prediction did not reproduce")
            sets[name] = dict(
                roofs=len(rows),
                totals=summed(rows),
                byRegion={
                    s: summed([r for r in rows if r["region"] == s])
                    for s in ("Bern", "Christchurch")
                },
                areas=old["areas"],
                parentPerRoofSha256=digest(path),
            )
    if checkpoint != digest(model.REGISTRATION):
        raise ValueError("Valley registration changed during the benchmark")
    atomic_json(REPORT / "held-out.json", dict(registration=checkpoint, sets=sets))


def local():
    previous = {r["object"]: r for r in read(OLD / "local.json")["roofs"]}
    rows = []
    for record, scene, obj, labels, complete, photo in human_cases(Path("data")):
        old = previous[obj["id"]]
        if (scene["image_sha256"], record["reviewSha256"], complete) != (
            old["photo"],
            old["human"],
            old["complete"],
        ):
            raise ValueError("Signed reference changed")
        matrix = np.asarray(scene["meters_to_pixel"])
        refs = {
            k: [(np.c_[p, [1, 1]] @ matrix).tolist() for kind, p in labels if kind == k]
            for k in ("ridge", "hip", "valley")
        }
        g = scene_model.grid(scene)[1]
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        prior, new = predict_pair(photo, roof, g)
        result = score(prior, new, refs, roof, g, complete, None)
        for tier in ("automatic", "review"):
            if (
                abs(result[tier]["before"]["coveredM"] - old[tier]["valley"]["after"]["coveredM"])
                > 1e-4
            ):
                raise ValueError("Human reference does not reproduce earlier coverage")
        rows.append(
            dict(
                address=old["address"],
                scene=scene["id"],
                object=obj["id"],
                signed=record["reviewSha256"],
                source=scene["image_sha256"],
                complete=complete,
                refs=refs["valley"],
                before=prior,
                after=new,
                **result,
            )
        )
    if {r["object"] for r in rows} != set(previous):
        raise ValueError("Missing signed roof")
    atomic_json(
        REPORT / "human-edits.json",
        dict(registration=digest(model.REGISTRATION), roofs=rows, totals=summed(rows)),
    )
    ctx = read(OLD.parent / "cambridge-hips/detector-input.json")
    source = OLD.parent / "cambridge-hips/original.png"
    archive = read(OLD.parent / "cambridge-network/historical-marks.json")
    old = read(OLD.parent / "ridge-crossings-v12-1/cambridge.json")
    if not digest(source) == ctx["sourceSha256"] == archive["sourceSha256"] == old["photo"]:
        raise ValueError("Cambridge frame changed")
    with Image.open(source) as file:
        prior, new = predict_pair(
            file.convert("RGB"), Polygon(ctx["eave"]["ring"], ctx["eave"]["holes"]), ctx["gsd"]
        )
    if prior != old["after"]:
        raise ValueError("Cambridge ridge-crossing correction did not reproduce")
    refs = {k: marks(archive["lines"], k) for k in ("ridge", "hip", "valley")}
    atomic_json(
        REPORT / "cambridge.json",
        dict(
            registration=digest(model.REGISTRATION),
            source=digest(source),
            provenance=archive["provenance"],
            refs=refs["valley"],
            before=prior,
            after=new,
            **score(
                prior,
                new,
                refs,
                Polygon(ctx["eave"]["ring"], ctx["eave"]["holes"]),
                ctx["gsd"],
                False,
                None,
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["local", "regional"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    local() if args.action == "local" else regional(args.workers)
