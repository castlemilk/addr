"""Replay v13 and the independently calibrated recovery model on the same roofs and labels."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_valley_recovery as model
from .. import scene_roof_network as scenes
from ..evaluate_valleys import human_cases
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..query_scene_folds import parallel_valley_checks
from ..scene_fold_evidence import REVIEWS, read_review
from ..scene_training import atomic_json
from .continuity_cases import cases
from .evaluate_roof_crests import marks, read
from .evaluate_valley_network import layers, summed, valley_score
from .fit_valley_network import REPORT as V13
from .fit_valley_network import WORK as DEV
from .fit_valley_network import case_keys
from .fit_valley_recovery import REPORT
from .prepare_direct_valleys import digest
from .train_line_continuity import REPORT as V12


def match_ids(refs, rows, g):
    predictions = [r["points"] for r in rows if r["kind"] == "valley"]
    return {
        i
        for i, _ in line_match_pairs(
            (np.asarray(refs) * g).tolist(), (np.asarray(predictions) * g).tolist()
        )
    }


def changes(before, after, refs, roof, g, complete, clf):
    cache, result = {}, {}
    for tier, old in layers(before).items():
        new = layers(after)[tier]
        if old["apexes"] != new["apexes"] or [r for r in old["lines"] if r["kind"] != "valley"] != [
            r for r in new["lines"] if r["kind"] != "valley"
        ]:
            raise ValueError("A ridge, hip or apex changed in a valley-only comparison")
        result[tier] = {
            k: valley_score(refs, v["lines"], roof, g, complete, clf, cache)
            for k, v in (("before", old), ("after", new))
        }
        a, b = (match_ids(refs["valley"], v["lines"], g) for v in (old, new))
        result[tier].update(recovered=sorted(b - a), lost=sorted(a - b))
    return result


def diagnostics(pool, weights, automatic, old, after, refs, g, card):
    # Reference lines are used here, after producing the drawing, to locate the failing stage.
    if pool is None:
        previous = match_ids(refs, old["lines"], g)
        final = match_ids(refs, after["lines"], g)
        return [
            dict(
                mark=i + 1,
                before=i in previous,
                after=i in final,
                stage="matched" if i in final else "no usable original-image candidates",
                candidates=0,
                bestScore=None,
            )
            for i in range(len(refs))
        ]
    probabilities = model.evidence.branch.probabilities(pool.features, weights)
    lookup, new = model.choices(pool, weights)
    keep, _ = model.retained(old["lines"], lookup, card["review"]["retain"])
    prev = match_ids(refs, old["lines"], g)
    final = match_ids(refs, after["lines"], g)
    paths = [np.asarray(r["points"]) for r in keep]
    reserved = model.alternate_axes(old, automatic)
    emitted = {tuple(np.asarray(r["points"]).flatten()) for r in new}
    rows = []
    for j, ref in enumerate(refs):
        ref = (np.asarray(ref) * g).tolist()
        indices = [
            i for i, p in enumerate(pool.points) if line_match_pairs([ref], [(p * g).tolist()])
        ]
        possible = []
        for i in indices:
            if i < len(pool.existing):
                continue
            p = pool.points[i].round(4)
            if (
                tuple(p.flatten()) in emitted
                and not model.optical.conflict(p, paths, g)
                and not any(model.optical.direct.duplicate(p, q, g) for q in reserved)
            ):
                possible.append(i)
        if j in final:
            state = "matched"
        elif not indices:
            state = "candidate geometry misses the mark"
        elif max(probabilities[i] for i in indices) < card["review"]["add"]:
            state = "candidate below admission cutoff"
        elif not possible:
            state = "candidate conflicts with a retained fold or falls outside the shortlist"
        else:
            state = "another branch took the slot or overlapping span"
        rows.append(
            dict(
                mark=j + 1,
                before=j in prev,
                after=j in final,
                stage=state,
                candidates=len(indices),
                bestScore=round(max((probabilities[i] for i in indices), default=0.0), 5),
            )
        )
    return rows


def deployed():
    return model.registered(model.REGISTRATION.read_bytes(), model.prior.REGISTRATION.read_bytes())


def assisted_manchester(card, weights):
    earlier = read(V13.parent / "valley-branches/255a.json")
    folder = Path("data/scenes") / earlier["scene"]
    scene = read(folder / "latest.json")
    obj = next(r for r in scene["objects"] if r["id"] == earlier["object"])
    packet = REVIEWS / scene["id"] / (obj["id"] + ".json")
    if (
        digest(packet) != earlier["assistedReferenceSha256"]
        or scene["image_sha256"] != earlier["sourceSha256"]
    ):
        raise ValueError("The Manchester image or assisted lines changed")
    roof, g = Polygon(obj["ring"], obj.get("holes") or []), scenes.grid(scene)[1]
    photo = scenes.read_source(folder, scene)
    _, seams, _, _ = read_review(packet, scene, obj, roof)
    refs = [s["points"] for s in seams]
    before = model.prior.predict(photo, roof, g)
    after = model.refine(photo, roof, g, before, card, weights)
    draws = {}
    for key, drawing in (("before", before), ("after", after)):
        draws[key] = {
            tier: [seams[i]["id"] for i in sorted(match_ids(refs, layer["lines"], g))]
            for tier, layer in layers(drawing).items()
        }
    atomic_json(
        REPORT / "manchester.json",
        dict(
            registration=digest(model.REGISTRATION),
            source=scene["image_sha256"],
            scene=scene["id"],
            object=obj["id"],
            reference=digest(packet),
            seams=len(seams),
            referenceType="assisted unclassified seams",
            matchedLocations=draws,
            before=before,
            after=after,
        ),
    )


def local():
    card, weights = deployed()
    rows = []
    saved = {r["object"]: r for r in read(V13 / "human-edits.json")["roofs"]}
    for record, scene, obj, labels, complete, photo in human_cases(Path("data")):
        old = saved[obj["id"]]
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = scenes.grid(scene)[1]
        before = model.prior.predict(photo, roof, g)
        if (record["reviewSha256"], scene["image_sha256"], before) != (
            old["signed"],
            old["source"],
            old["after"],
        ):
            raise ValueError("Human reference or v13 drawing changed")
        refs = {
            k: [
                (np.c_[v, [1, 1]] @ np.asarray(scene["meters_to_pixel"])).tolist()
                for kind, v in labels
                if kind == k
            ]
            for k in ("valley", "ridge", "hip")
        }
        after = model.refine(photo, roof, g, before, card, weights)
        comparison = changes(before, after, refs, roof, g, complete, None)
        for t in comparison:
            if comparison[t]["before"] != old[t]["after"]:
                raise ValueError("Previous signed score did not reproduce")
        audit = diagnostics(
            model.evidence.measure(photo, roof, g, before),
            weights,
            before,
            before["reviewCrests"],
            after["reviewCrests"],
            refs["valley"],
            g,
            card,
        )
        rows.append(
            dict(
                address=old["address"],
                scene=scene["id"],
                object=obj["id"],
                signed=old["signed"],
                source=old["source"],
                complete=complete,
                gsd=g,
                refs=refs["valley"],
                before=before,
                after=after,
                branches=audit,
                parallelValleysForReview=parallel_valley_checks(photo, roof, g, after),
                **comparison,
            )
        )
    if {r["object"] for r in rows} != set(saved):
        raise ValueError("Missing signed roof")
    atomic_json(
        REPORT / "human-edits.json",
        dict(registration=digest(model.REGISTRATION), roofs=rows, totals=summed(rows)),
    )
    archive = V13.parent / "cambridge-network/historical-marks.json"
    ctx = read(V13.parent / "cambridge-hips/detector-input.json")
    raster = V13.parent / "cambridge-hips/original.png"
    old = read(V13 / "cambridge.json")
    if digest(raster) != old["source"] or read(archive)["sourceSha256"] != old["source"]:
        raise ValueError("Archived photo changed")
    roof = Polygon(ctx["eave"]["ring"], ctx["eave"]["holes"])
    g = ctx["gsd"]
    refs = {k: marks(read(archive)["lines"], k) for k in ("ridge", "hip", "valley")}
    with Image.open(raster) as f:
        photo = f.convert("RGB")
        before = model.prior.predict(photo, roof, g)
        if before != old["after"]:
            raise ValueError("Archived v13 drawing changed")
        after = model.refine(photo, roof, g, before, card, weights)
    atomic_json(
        REPORT / "cambridge.json",
        dict(
            registration=digest(model.REGISTRATION),
            provenance=old["provenance"],
            source=old["source"],
            before=before,
            after=after,
            refs=refs["valley"],
            **changes(before, after, refs, roof, g, False, None),
        ),
    )
    print("Signed roofs", len(rows), summed(rows)["review"], flush=True)
    assisted_manchester(card, weights)


def region(job):
    cv2.setNumThreads(1)
    card, weights = deployed()
    out = []
    for uid, photo, roof, g, refs, clf in cases(job):
        before = model.prior.predict(photo, roof, g)
        after = model.refine(photo, roof, g, before, card, weights)
        place, ident = case_keys(job, [uid])[0]
        out.append(
            dict(
                region=place,
                area=job,
                id=ident,
                **changes(before, after, refs, roof, g, clf is None, clf),
            )
        )
    print(job, len(out), flush=True)
    return out


def compare_old(totals, previous):
    for tier in totals:
        for k, v in totals[tier]["before"].items():
            if abs(v - previous[tier]["after"][k]) > 0.001:
                raise ValueError(f"V13 {tier} {k} diverged from the published baseline")


def regional(workers):
    sha = digest(model.REGISTRATION)
    old = read(V13 / "held-out.json")
    if old["registration"] != digest(model.prior.REGISTRATION):
        raise ValueError("V13 baseline changed")
    dev = read(DEV / "dev-ids.json")
    exclude = {tuple(k) for v in dev.values() for k in v}
    result = {}
    ledger = []
    with ProcessPoolExecutor(workers) as pool:
        for split, prev in old["sets"].items():
            reference = V12 / (split + "-roofs.json.gz")
            if digest(reference) != prev["parentPerRoofSha256"]:
                raise ValueError("Test roof roster changed")
            known = {
                (r["region"], r["id"]) for r in json.loads(gzip.decompress(reference.read_bytes()))
            }
            rows = [r for part in pool.map(region, prev["areas"]) for r in part]
            tested = {(r["region"], r["id"]) for r in rows}
            if tested != known or len(rows) != len(known) or tested & exclude:
                raise ValueError("Missing, duplicate or overlapping test roof")
            exclude.update(tested)
            totals = summed(rows)
            compare_old(totals, prev["totals"])
            places = {
                p: summed([r for r in rows if r["region"] == p]) for p in ("Bern", "Christchurch")
            }
            for p in places:
                compare_old(places[p], prev["byRegion"][p])
            result[split] = dict(
                roofs=len(rows), areas=prev["areas"], totals=totals, byRegion=places
            )
            ledger.extend([dict(split=split, **r) for r in rows])
    if sha != digest(model.REGISTRATION):
        raise ValueError("Weights changed during evaluation")
    path = REPORT / "held-out-roofs.json.gz"
    packed = gzip.compress(json.dumps(ledger, separators=(",", ":")).encode(), mtime=0)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(packed)
    temp.replace(path)
    nets = {
        t: dict(
            recovered=sum(len(r[t]["recovered"]) for r in ledger),
            lost=sum(len(r[t]["lost"]) for r in ledger),
        )
        for t in ("automatic", "review")
    }
    atomic_json(
        REPORT / "held-out.json",
        dict(
            registration=sha,
            sets=result,
            totals=summed(ledger),
            branchChanges=nets,
            roofs=len(ledger),
            perRoofSha256=digest(path),
        ),
    )
    print("Held-out roofs", len(ledger), summed(ledger)["review"], nets, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["local", "regional"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    if args.action == "local":
        local()
    else:
        regional(args.workers)
