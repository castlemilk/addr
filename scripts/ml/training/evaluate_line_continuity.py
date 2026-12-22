"""Compare the locked continuity detector with v11 using exactly the same pixels and fold labels."""

import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import translate
from shapely.geometry import Polygon

from .. import roof_line_continuity as model
from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import edit_crest_weights as v10
from . import edit_wing_ridges as v11
from . import reserve_line_continuity as reservation
from . import valley_review_confirmation as sources
from .continuity_cases import cases
from .evaluate_roof_crests import marks, metric_coords, read
from .measure_line_continuity import compare, totals
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs
from .train_line_continuity import REPORT, WORK


def header():
    return dict(
        checkpointSha256=read(model.REGISTRATION)["checkpointSha256"],
        registrationSha256=digest(model.REGISTRATION),
    )


def measure(photo, roof, g, refs, complete, classify):
    old = model.v11.predict(photo, roof, g)
    card, w = model.registered(model.REGISTRATION.read_bytes())
    new = model.drawing(photo, roof, g, old, w, card)
    return compare(refs, old, new, g, complete, classify), old, new


def verify_baseline(results, old):
    for tier in ("automatic", "review"):
        a, b = results[tier]["ridge"]["before"], old[tier]["edited"]["ridge"]
        for k in ("marked", "drawn", "matched", "missed", "coveredM", "markedM"):
            if abs(a[k] - b[k]) > 0.00011:
                raise ValueError(
                    f"Historical ridge baseline changed on {tier} {k}: {a[k]} vs {b[k]}"
                )


def local():
    REPORT.mkdir(parents=True, exist_ok=True)
    historic = {r["object"]: r for r in read(v11.REPORT / "local.json")["roofs"]}
    rows = []
    for record, scene, obj, labels, checked, photo in human_cases(Path("data")):
        old = historic[obj["id"]]
        if (scene["image_sha256"], record["reviewSha256"], checked) != (
            old["photo"],
            old["human"],
            old["complete"],
        ):
            raise ValueError("Signed reference or native aerial changed")
        frame = np.array(scene["pixel_to_meters"])
        refs = {
            k: [
                ((np.array(p) - frame[2]) @ np.linalg.inv(frame[:2])).tolist()
                for kind, p in labels
                if kind == k
            ]
            for k in model.KINDS
        }
        result, _, _ = measure(
            photo,
            Polygon(obj["ring"], obj.get("holes") or []),
            network.grid(scene)[1],
            refs,
            checked,
            None,
        )
        verify_baseline(result, old)
        rows.append(
            {
                **{k: old[k] for k in ("address", "scene", "object", "complete", "photo", "human")},
                **result,
            }
        )
    if len(rows) != len(historic):
        raise ValueError("Missing signed local roof")
    atomic_json(REPORT / "local.json", dict(**header(), roofs=rows, totals=totals(rows)))
    folder = REPORT.parent
    source = folder / "cambridge-hips/original.png"
    case = read(folder / "cambridge-hips/detector-input.json")
    human = read(folder / "cambridge-network/historical-marks.json")
    if {case["sourceSha256"], human["sourceSha256"]} != {digest(source)}:
        raise ValueError("Different aerial frames at Cambridge")
    with Image.open(source) as f:
        im = f.convert("RGB")
    refs = {k: marks(human["lines"], k) for k in model.KINDS}
    g = case["gsd"]
    result, before, after = measure(
        im, Polygon(case["eave"]["ring"], case["eave"]["holes"]), g, refs, False, None
    )
    verify_baseline(result, read(v11.REPORT / "cambridge.json"))
    ref = [r for r in human["lines"] if r["kind"] == "ridge"]
    gt = metric_coords(refs["ridge"], g)
    strokes = [
        {"id": r["id"], "lengthM": round(float(np.linalg.norm(np.diff(p, axis=0))), 4)}
        for r, p in zip(ref, gt, strict=True)
    ]
    for name, layer in (("before", before), ("after", after)):
        p = metric_coords(marks(layer["reviewCrests"]["lines"], "ridge"), g)
        matched = {i for i, _ in line_match_pairs(gt, p)}
        for i, s in enumerate(strokes):
            s[name] = {
                "coveredM": coverage([gt[i]], p)["human"]["matchedM"],
                "matched": i in matched,
            }
    scene_dir = Path("data/scenes/house-30286")
    scene = read(scene_dir / "latest.json")
    obj = next(o for o in scene["objects"] if o["id"] == "37ff5c02f77869d5")
    full = network.read_source(scene_dir, scene)
    x, y, width, height = case["sourceCrop"]
    if scene["image_sha256"] != case["sourceFullSha256"] or not np.array_equal(
        np.asarray(full.crop((x, y, x + width, y + height)).convert("RGB")), np.asarray(im)
    ):
        raise ValueError("Saved-scene pixels differ from the registered Cambridge crop")
    live_poly = Polygon(obj["ring"], obj.get("holes") or [])
    archive_poly = translate(Polygon(case["eave"]["ring"], case["eave"]["holes"]), xoff=x, yoff=y)
    registered_refs = {
        k: (np.asarray(lines, float).reshape(-1, 2, 2) + [x, y]).tolist()
        for k, lines in refs.items()
    }
    live_metrics, live_before, live_after = measure(
        full, live_poly, g, registered_refs, False, None
    )
    controlled, _, _ = measure(full, archive_poly, g, registered_refs, False, None)
    # Keep the detector's own earlier seeds fixed while moving them into the full
    # aerial. This isolates the new continuation heads from upstream seed generation.
    offset = np.array([x, y])

    def into_scene(layer):
        return {
            **layer,
            "lines": [
                {**r, "points": (np.asarray(r["points"]) + offset).tolist()} for r in layer["lines"]
            ],
            "apexes": [
                {**r, "point": (np.asarray(r["point"]) + offset).tolist()} for r in layer["apexes"]
            ],
        }

    transplanted = {**into_scene(before), "reviewCrests": into_scene(before["reviewCrests"])}
    card, weights = model.registered(model.REGISTRATION.read_bytes())
    full_retrace = model.drawing(full, archive_poly, g, transplanted, weights, card)
    seeded = compare(registered_refs, transplanted, full_retrace, g, False, None)
    old_geometry = {
        r["id"]: np.asarray(r["points"]) + offset for r in after["reviewCrests"]["lines"]
    }
    new_geometry = {r["id"]: np.asarray(r["points"]) for r in full_retrace["reviewCrests"]["lines"]}
    discrepancy = (
        max(np.abs(new_geometry[i] - p).max() for i, p in old_geometry.items())
        if old_geometry.keys() == new_geometry.keys() and old_geometry
        else None
    )
    live = dict(
        scene=scene["id"],
        object=obj["id"],
        fullPhoto=scene["image_sha256"],
        sourceCrop=case["sourceCrop"],
        eaveIoU=archive_poly.intersection(live_poly).area / archive_poly.union(live_poly).area,
        currentOutline=live_metrics,
        fullImageArchivedOutline=controlled,
        fullImageArchivedSeeds=seeded,
        fixedSeedMaximumPixelChange=discrepancy,
        before=live_before,
        after=live_after,
    )
    atomic_json(
        REPORT / "cambridge.json",
        dict(
            **header(),
            photo=digest(source),
            human=digest(folder / "cambridge-network/historical-marks.json"),
            provenance=human["provenance"],
            metrics=result,
            ridgeStrokes=strokes,
            savedScene=live,
            before=before,
            after=after,
        ),
    )
    print("Cambridge review ridge", result["review"]["ridge"], flush=True)


def end_challenge(photo, roof, g, refs, uid):
    """A predeclared 30% shortening with a paired unshortened control; no reference enters scoring."""
    card, w = model.registered(model.REGISTRATION.read_bytes())
    frame = model.Aerial(photo, roof, g)
    out = []
    for kind in model.KINDS:
        eligible = [
            np.array(p, float) for p in refs[kind] if np.linalg.norm(np.diff(p, axis=0)) * g >= 5
        ]
        if not eligible:
            continue
        token = hashlib.sha256((str(uid) + kind).encode()).digest()
        full = eligible[int.from_bytes(token[:4], "big") % len(eligible)]
        if token[4] % 2:
            full = full[::-1]
        u, px = model.unit(full)
        for state, frac in (("shortened", 0.7), ("full", 1.0)):
            seed = np.array([full[0], full[0] + frac * (full[1] - full[0])])
            layer = {
                "lines": [{"id": "seed", "kind": kind, "score": 0.9, "points": seed.tolist()}],
                "apexes": [],
            }
            hints = model.reconstruct(frame, layer, w, card["review"])["lines"]
            reach = (np.array(hints[0]["points"])[1] - full[0]) @ u
            err = (px - reach) * g
            out.append(
                dict(
                    kind=kind,
                    state=state,
                    missingBefore=(1 - frac) * px * g,
                    missingAfter=max(0, err),
                    overshoot=max(0, -err),
                    changed=bool(abs(reach - frac * px) * g > 0.05),
                )
            )
    return out


def area(job):
    cv2.setNumThreads(1)
    key, group = job
    region = "Bern" if group.endswith("bern") else "Christchurch"
    rows = []
    for uid, photo, roof, g, refs, classify in cases(job):
        result, _, _ = measure(photo, roof, g, refs, region == "Bern", classify)
        challenge = end_challenge(photo, roof, g, refs, uid) if group == "independent-bern" else []
        rows.append(dict(region=region, area=key, id=str(uid), **result, challenge=challenge))
    print(key, len(rows), flush=True)
    return rows


def read_gzip(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def regional(workers, *, additional_only=False):
    fixed = jobs("test")
    nz = sorted(read(sources.SEALED_LINZ)["windows"])
    repeated = [
        (sorted(read(sources.SEALED_SWISS)["tiles"])[2], "sealed-bern"),
        *[(k, "sealed-nz") for k in nz[2:4]],
    ]
    fresh = [
        *[(k, "independent-bern") for k in reservation.AREAS],
        *[(k, "sealed-nz") for k in nz[4:6]],
    ]
    cohorts = {"regression": fixed + repeated, "additional": fresh}
    old = {
        (r["region"], r["id"]): r
        for part in ("regression", "fresh")
        for r in read_gzip(v11.REPORT / (part + "-roofs.json.gz"))
    }
    used = set(map(tuple, read(WORK / "development-ids.json"))) | set(
        map(tuple, read(v11.WORK / "development-ids.json"))
    )
    used.update(("Bern", i) for i in read(v11.WORK / "position.json")["surveyedTrainingRoofs"])
    used.update(tuple(v.split("/", 1)) for v in read(v10.REPORT / "confirmation.json")["ids"])
    for split in ("train", "validation"):
        for file in (v10.WORK / split).glob("*.npz"):
            with np.load(file, allow_pickle=False) as data:
                used.update(
                    ("Bern" if file.stem.endswith("-bern") else "Christchurch", str(i))
                    for i in data["ids"]
                )
    if additional_only:
        meta = read(REPORT / "regression.json")
        archive = REPORT / "regression-roofs.json.gz"
        if (
            any(meta[k] != v for k, v in header().items())
            or digest(archive) != meta["perRoofSha256"]
            or {(r["region"], r["id"]) for r in read_gzip(archive)} != set(old)
        ):
            raise ValueError("Run the matching regression comparison first")
        used.update(old)
        cohorts = {"additional": fresh}
    with ProcessPoolExecutor(workers) as pool:
        for name, batch in cohorts.items():
            rows = [r for group in pool.map(area, batch) for r in group]
            ids = {(r["region"], r["id"]) for r in rows}
            if not ids or len(ids) != len(rows) or ids & used:
                raise ValueError("Duplicate physical roof or development leakage")
            if name == "regression":
                if set(old) != ids:
                    raise ValueError("Changed roof set in regression")
                for r in rows:
                    verify_baseline(r, old[(r["region"], r["id"])])
            used |= ids
            REPORT.mkdir(parents=True, exist_ok=True)
            p = REPORT / (name + "-roofs.json.gz")
            tmp = p.with_suffix(".pending")
            tmp.write_bytes(
                gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
            )
            os.replace(tmp, p)
            challenge = [x for r in rows for x in r["challenge"]]
            controls = {}
            for state in ("shortened", "full"):
                for kind in model.KINDS:
                    q = [c for c in challenge if c["state"] == state and c["kind"] == kind]
                    if q:
                        controls[state + "-" + kind] = {
                            "seeds": len(q),
                            **{
                                k: round(sum(c[k] for c in q), 4)
                                for k in ("missingBefore", "missingAfter", "overshoot", "changed")
                            },
                        }
            atomic_json(
                REPORT / (name + ".json"),
                dict(
                    **header(),
                    roofs=len(rows),
                    areas=batch,
                    byRegion={
                        k: {
                            "roofs": sum(r["region"] == k for r in rows),
                            "totals": totals([r for r in rows if r["region"] == k]),
                        }
                        for k in ("Bern", "Christchurch")
                    },
                    totals=totals(rows),
                    endpointChallenge=controls,
                    perRoofSha256=digest(p),
                ),
            )
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=("local", "regional"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--additional-only", action="store_true")
    args = ap.parse_args()
    local() if args.group == "local" else regional(
        args.workers, additional_only=args.additional_only
    )
