"""Measure paired reference metres, one-to-one misses and height-confirmed errors at a fixed review budget."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import fold_retrace as base
from . import roof_fold_detail, valley_check_selection, valley_endpoints
from . import scene_roof_network as network
from .evaluate_fold_retrace import EXAMPLE, read
from .evaluate_valley_branches import FIELDWORK, HISTORY, marks, metric
from .evaluate_valley_junctions import OUT as BASELINE
from .evaluate_valley_junctions import VARIANTS, views
from .evaluate_valleys import compare, human_cases
from .experiments.roof_benchmark.fold_coverage import coverage
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_fold_evidence import REVIEWS, read_review
from .scene_fold_model import compose
from .scene_training import atomic_json
from .training import train_fold_retrace as nz
from .training.train_valley_endpoints import labeled_roofs
from .training.valley_endpoint_cases import (
    FRESH,
    FRESH_BERN,
    WEST_BERN,
    WORK,
    batches,
    bern_sets,
    source_digest,
)

OUT = BASELINE.parent / "valley-endpoints"


def version_pair():
    return dict(
        before=base.model_identity(endpoints=False)["checkpointSha256"],
        after=base.model_identity(review_selection=False)["checkpointSha256"],
        implementation=base.implementation_digest(),
    )


def reference_sources():
    def verify(path, expected):
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Changed reference source {path}")
        return actual

    jobs = batches("heldout") + batches("confirmation")
    swiss = {}
    archives = {}
    for key in (key for key, group in jobs if group == "bern"):
        folder, spec = bern_sets()[key]
        receipt = read(folder / "survey-partitions.json")
        data = (folder / "bern.citygml.zip").resolve()
        if data not in archives:
            archives[data] = verify(data, receipt["source"])
        if archives[data] != receipt["source"]:
            raise ValueError("Survey source differs from the geometry receipt")
        swiss[key] = dict(
            aerial=spec["sha256"],
            survey=receipt["source"],
            geometry=verify(folder / (key + ".roofs.json"), receipt["partitions"][key]),
        )
    meta = read(nz.ELEVATION.parent / "manifest.json")
    heights = {
        r["path"]: verify(nz.ELEVATION.parent / r["path"], r["expected_sha256"])
        for r in meta["entries"].values()
        if r.get("epoch") == nz.ELEVATION.name and r.get("status") == "ok"
    }
    used = {
        str(p.relative_to(nz.ELEVATION.parent))
        for kind in ("dsm", "dem")
        for p in (nz.ELEVATION / kind).glob("*.tiff")
    }
    if set(heights) != used:
        raise ValueError("Unregistered laser surface")
    outlines = read(nz.IMAGERY / "outlines/manifest.json")["windows"]
    windows = {
        k: dict(
            aerial=read(nz.IMAGERY / "windows" / (k + ".json"))["sha256"],
            footprint=verify(nz.IMAGERY / "outlines" / (k + ".geojson"), outlines[k]["sha256"]),
        )
        for k in sorted({k for k, g in jobs if g != "bern"})
    }
    return dict(bern=swiss, christchurch=dict(windows=windows, heightRasters=heights))


def total(rows, variants):
    return {
        name: {
            k: sum(r[name].get(k, 0) for r in rows)
            for k in sorted(set().union(*(r[name] for r in rows)))
        }
        for name in variants
    }


def external_metrics(refs, coords, categories, bern):
    pairs = line_match_pairs(refs, coords)
    taken = {j for i, j in pairs}
    extra = np.array([c for i, c in enumerate(categories) if i not in taken])
    result = dict(
        matched=len(pairs),
        missed=len(refs) - len(pairs),
        drawn=len(coords),
        unmatched=len(extra),
        confirmedFalsePositives=int(np.isin(extra, (0, 2)).sum()),
        unmatchedOnTrough=int((extra == 1).sum()),
        unresolved=int((extra < 0).sum()),
    )
    if bern:
        result["confirmedSteps"] = int((extra == 2).sum())
    measure = coverage(refs, coords)
    result.update(
        markedM=round(measure["human"]["totalM"], 5),
        matchedM=round(measure["human"]["matchedM"], 5),
        drawnM=round(measure["proposed"]["totalM"], 5),
        supportedDrawnM=round(measure["proposed"]["matchedM"], 5),
    )
    return result, pairs


def external(job):
    key, group = job
    saved = read(WORK / (key + "-" + group + ".json"))
    if saved["signature"] != {
        "source": source_digest(key, group),
        "model": base.model_identity(endpoints=False)["checkpointSha256"],
    }:
        raise ValueError("Unregistered snapshot")
    rows = []
    for ident, photo, roof, g, refs, world, types in labeled_roofs(job):
        snap = saved["roofs"][ident]
        tr, old, cur = snap["trace"], snap["previousSurvey"], snap["shortlist"]
        new = valley_endpoints.refine(tr, photo, roof, g)
        chosen = valley_check_selection.select(cur, old, tr, photo, roof, g, tr["lines"])
        checks = valley_endpoints.apply_to_checks(chosen, new, g)
        if len(checks) != len(cur):
            raise ValueError("Review budget changed")
        variants = {
            k + view: pred
            for k, trace, queue in (("before", tr, cur), ("after", new, checks))
            for view, pred in views(trace["lines"], trace, queue).items()
        }
        # Classify each distinct geometry once on the identical surveyed surface.
        predicted = {tuple(np.array(r["points"]).flatten()) for v in variants.values() for r in v}
        native = np.array(sorted(predicted)).reshape(-1, 2, 2)
        refkind = dict(zip(sorted(predicted), types(native), strict=True))
        row = dict(building=ident, marked=len(refs), sourceArea=key)
        markmap = {}
        for variant, rs in variants.items():
            pts = [r["points"] for r in rs]
            label = [refkind[tuple(np.asarray(p).flatten())] for p in pts]
            row[variant], hits = external_metrics(refs, world(pts).tolist(), label, group == "bern")
            if variant.endswith("Two"):
                markmap[variant] = {str(i + 1): rs[j]["id"] for i, j in hits}
        if group != "bern":
            pre = [r for r in tr["lines"] if r["kind"] == "valley"] + old
            markmap["precedingTwo"] = {
                str(i + 1): pre[j]["id"]
                for i, j in line_match_pairs(refs, world([r["points"] for r in pre]).tolist())
            }
            row["shortlistMatches"] = markmap
            row["branchLengthsM"] = [
                round(float(np.linalg.norm(np.diff(r, axis=0))), 3) for r in refs
            ]
        rows.append(row)
    path = OUT / (key + ".json") if group == "bern" else WORK / (key + "-" + group + "-scored.json")
    atomic_json(
        path,
        dict(
            source=source_digest(key, group),
            model=version_pair(),
            roofs=len(rows),
            marked=sum(r["marked"] for r in rows),
            totals=total(rows, VARIANTS),
            perRoof=rows,
        ),
    )
    print(key, group, len(rows), flush=True)


def check_baseline(new, old):
    if new.keys() != old.keys():
        raise ValueError("Held-out building identities differ")
    for bid, r in new.items():
        if r["marked"] != old[bid]["marked"]:
            raise ValueError("Reference changed")
        for suffix in ("Auto", "Two", "All"):
            for k, v in old[bid]["after" + suffix].items():
                if r["before" + suffix][k] != v:
                    raise ValueError(f"Released result changed on {bid} / {suffix} / {k}")


def collect():
    fresh_keys = {k for k, _ in batches("confirmation")}
    jobs = batches("heldout") + batches("confirmation")
    signature = version_pair()

    def scored(key, group):
        path = (
            OUT / (key + ".json")
            if group == "bern"
            else WORK / (key + "-" + group + "-scored.json")
        )
        report = read(path)
        if report["model"] != signature or report["source"] != source_digest(key, group):
            raise ValueError(
                f"Cannot combine scores from different model or source versions on {key}"
            )
        return report["perRoof"]

    sets = {}
    for region, file in (
        ("original", "christchurch"),
        ("additional", "christchurch-confirmation"),
        ("fresh", "christchurch-fresh"),
    ):
        rows = [r for key, group in jobs if group == region for r in scored(key, group)]
        sets[file] = rows
        atomic_json(
            OUT / (file + ".json"),
            dict(
                roofs=len(rows),
                marked=sum(r["marked"] for r in rows),
                newConfirmation=region == "fresh",
                model=signature,
                totals=total(rows, VARIANTS),
                perRoof=rows,
            ),
        )
    sets.update({key: scored(key, group) for key, group in jobs if group == "bern"})
    oldids = set()
    for k, rows in sets.items():
        ids = {str(r["building"]): r for r in rows}
        if len(rows) != len(ids) or set(ids) & oldids:
            raise ValueError("Duplicate external roof")
        oldids.update(ids)
        if k != "christchurch-fresh" and k not in fresh_keys:
            check_baseline(
                ids, {str(r["building"]): r for r in read(BASELINE / (k + ".json"))["perRoof"]}
            )
    nz = sets["christchurch"] + sets["christchurch-confirmation"]
    bern = [
        r for key, rows in sets.items() if key[0].isdigit() and key not in fresh_keys for r in rows
    ]
    west_keys = set(read(WEST_BERN)["tiles"])
    fresh_bern = [r for key in sorted(fresh_keys - west_keys) for r in sets[key]]
    west_bern = [r for key in sorted(west_keys) for r in sets[key]]
    audit = []
    for r in nz:
        m = r["shortlistMatches"]
        for i, length in enumerate(r["branchLengthsM"], start=1):
            prior, before, after = (
                m[k].get(str(i)) for k in ("precedingTwo", "beforeTwo", "afterTwo")
            )
            if bool(prior) != bool(before) or bool(before) != bool(after):
                audit.append(
                    dict(
                        building=r["building"],
                        window=r["sourceArea"],
                        mark=i,
                        lengthM=length,
                        preceding=prior,
                        before=before,
                        after=after,
                    )
                )
    atomic_json(OUT / "christchurch-regressions.json", audit)
    groups = {
        k: dict(roofs=len(rs), marked=sum(r["marked"] for r in rs), totals=total(rs, VARIANTS))
        for k, rs in (
            ("Bern", bern),
            ("Christchurch", nz),
            ("established", bern + nz),
            ("freshChristchurch", sets["christchurch-fresh"]),
            ("freshBern", fresh_bern),
            ("westBern", west_bern),
        )
    }
    for r in groups.values():
        for data in r["totals"].values():
            for k in ("markedM", "matchedM", "drawnM", "supportedDrawnM"):
                data[k] = round(data[k], 4)
    atomic_json(
        OUT / "heldout.json",
        dict(
            beforeModel=base.model_identity(endpoints=False),
            afterModel=base.model_identity(review_selection=False),
            implementation=base.implementation_digest(),
            referenceSources=reference_sources(),
            westBernManifestSha256=hashlib.sha256(WEST_BERN.read_bytes()).hexdigest(),
            freshBernManifestSha256=hashlib.sha256(FRESH_BERN.read_bytes()).hexdigest(),
            freshBuildingsSha256=hashlib.sha256(FRESH.read_bytes()).hexdigest(),
            groups=groups,
        ),
    )
    print(
        [
            (
                k,
                r["roofs"],
                r["marked"],
                [
                    (
                        v,
                        r["totals"][v]["missed"],
                        r["totals"][v]["confirmedFalsePositives"],
                        round(r["totals"][v]["matchedM"], 1),
                    )
                    for v in ("beforeTwo", "afterTwo")
                ],
            )
            for k, r in groups.items()
        ]
    )


def line_stats(reference, output, g):
    a, b = np.asarray(reference) * g, np.asarray(output) * g
    if np.linalg.norm(a - b[::-1], axis=1).sum() < np.linalg.norm(a - b, axis=1).sum():
        b = b[::-1]
    measured = coverage([a.tolist()], [b.tolist()])
    return dict(
        endGapM=np.linalg.norm(a - b, axis=1).round(4).tolist(),
        lengthM=round(np.linalg.norm(b[1] - b[0]), 4),
        markedM=round(measured["human"]["totalM"], 4),
        matchedM=round(measured["human"]["matchedM"], 4),
    )


def local():
    cases = []
    archived = {r["object"]: r for r in read(BASELINE / "human-edits.json")["perRoof"]}
    for rec, s, o, refs, complete, photo in human_cases(Path("data")):
        g = network.grid(s)[1]
        target = [p for k, p in refs if k == "valley"]
        source = [(np.c_[p, [1, 1]] @ network.grid(s)[0]).tolist() for p in target]
        row = dict(
            scene=s["id"],
            object=o["id"],
            address=s.get("title") or s["id"],
            marked=len(target),
            complete=complete,
            sourceSha256=s["image_sha256"],
            humanEditSha256=rec["reviewSha256"],
            humanSourcePixels=source,
            review={},
            branches={},
        )
        for stage, flag in (("before", False), ("after", True)):
            tr = base.scene_prediction(s, o, photo, endpoints=flag, review_selection=False)
            drawing = compose(s, o, photo, tr)
            queue = drawing["reviewQueue"]
            row["review"][stage] = dict(shortlist=queue, possible=marks(drawing["lines"], tr)[1])
            for view, rs in views(drawing["lines"], tr, queue).items():
                metric_pts = metric(rs, s["pixel_to_meters"])
                row[stage + view] = compare(refs, metric_pts, complete)
                if stage == "before" and row[stage + view] != archived[o["id"]]["after" + view]:
                    raise ValueError("Human baseline changed: " + s["id"])
                if view == "All":
                    row["branches"][stage] = [
                        dict(
                            mark=i + 1,
                            proposal=rs[j]["id"],
                            **line_stats(source[i], rs[j]["points"], g),
                        )
                        for i, j in line_match_pairs(target, metric_pts)
                    ]
        if len(row["review"]["after"]["shortlist"]) != len(row["review"]["before"]["shortlist"]):
            raise ValueError("Budget changed")
        cases.append(row)
        if s["id"] == "house-25822":
            roof = Polygon(o["ring"])
            from .valley_endpoint_figures import comparison

            comparison(
                OUT / "greenville.png",
                photo,
                roof,
                source,
                row["review"]["before"]["possible"],
                row["review"]["after"]["possible"],
                "7 Greenville Street",
                "Human valleys",
                "Three lines reach the outside eave. The fourth ends at the edge of a higher roof face.",
            )
    atomic_json(
        OUT / "human-edits.json",
        dict(
            roofs=len(cases),
            marked=sum(r["marked"] for r in cases),
            beforeModel=base.model_identity(endpoints=False),
            afterModel=base.model_identity(review_selection=False),
            totals=total(cases, VARIANTS),
            perRoof=cases,
        ),
    )
    manchester()


def manchester():
    from shapely.affinity import affine_transform

    from .valley_endpoint_figures import comparison

    fixture = read(EXAMPLE / "source.json")
    s = read(Path("data/scenes") / fixture["scene"]["id"] / "latest.json")
    o = next(r for r in s["objects"] if r["id"] == fixture["object"]["id"])
    roof = Polygon(o["ring"])
    g = network.grid(s)[1]
    photo = network.read_source(Path("data/scenes") / s["id"], s)
    cache = HISTORY / "imagery"
    detail = roof_fold_detail.registered_detail(s, photo, roof, g, cache)
    packet = REVIEWS / s["id"] / (o["id"] + ".json")
    _, seams, _, _ = read_review(packet, s, o, roof)
    old = read(BASELINE / "255a.json")
    if s["image_sha256"] != old["sourceSha256"] or detail[3] != old["detail"]:
        raise ValueError("Manchester source changed")
    report = dict(
        scene=s["id"],
        object=o["id"],
        sourceSha256=s["image_sha256"],
        detail=detail[3],
        fieldworkItem=FIELDWORK,
        assistedReferenceSha256=hashlib.sha256(packet.read_bytes()).hexdigest(),
        referenceType="Assisted unclassified geometry",
        referenceSeams=seams,
    )
    target = [(np.array(r["points"]) * g).tolist() for r in seams]
    focus = next(i for i, r in enumerate(seams) if r["id"] == "middle-west-return")
    focus_lines = []
    for stage, flag in (("before", False), ("after", True)):
        tr = base.scene_prediction(
            s, o, photo, detail_cache=cache, endpoints=flag, review_selection=False
        )
        drawing = compose(s, o, photo, tr)
        typed, possible = marks(drawing["lines"], tr)
        lines = typed + possible
        pairs = line_match_pairs(target, [(np.array(r["points"]) * g).tolist() for r in lines])
        mid = dict(pairs).get(focus)
        if mid is None:
            raise ValueError("Lost the middle-west branch")
        if stage == "before" and possible != old["after"]["possible"]:
            raise ValueError("Manchester baseline changed")
        focus_lines.append(lines[mid])
        report[stage] = dict(
            matchedSeams=len(pairs),
            automaticValleys=len(typed),
            possible=possible,
            firstTwo=drawing["reviewQueue"],
            middleWest=line_stats(seams[focus]["points"], lines[mid]["points"], g),
        )
    factor = detail[2]
    offset = (0.5 - detail[1]) * factor - 0.5

    def transform(p):
        return (np.array(p) * factor + offset).tolist()

    comparison(
        OUT / "255a.png",
        detail[0],
        affine_transform(roof, [factor, 0, 0, factor, *offset]),
        [transform(seams[focus]["points"])],
        *[[dict(points=transform(r["points"]))] for r in focus_lines],
        "255A Manchester Road",
        "Assisted reference",
        "Middle-west return on the registered 11.8 cm aerial. The fold type awaits a human review.",
        zoom=True,
    )
    atomic_json(OUT / "255a.json", report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("heldout", "local", "collect"))
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "heldout":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(external, batches("heldout") + batches("confirmation")))
        collect()
        from .valley_endpoint_figures import christchurch

        christchurch()
    elif args.stage == "local":
        local()
    else:
        collect()
