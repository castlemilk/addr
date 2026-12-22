"""Replay the locked edit on two additional survey tiles and two laser windows, selected by ID."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_crest_detail as model
from ..scene_training import atomic_json
from . import heldout_linz_branches as linz
from . import train_fold_retrace as nz
from . import valley_review_confirmation as source
from .edit_crest_weights import REPORT, WORK
from .evaluate_crest_edits import overall, same_frame
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_roof_crests import surveyed_crests
from .train_valley_branches import CACHE
from .train_valley_junctions import registered_roofs


def cases(region, area):
    if region == "Bern":
        rows = read(source.SEALED_SWISS)["tiles"]
        for uid, photo, roof, g, shift, tri in registered_roofs(
            source.WORK / "verification-bern", area, rows[area]
        ):
            truth = surveyed_crests(tri)

            def convert(points, g=g, shift=shift):
                xy = np.array(points, dtype=float).reshape(-1, 2)
                xy[:, 1] = 1000 - xy[:, 1]
                return xy / g - 0.5 + shift

            refs = {k: convert(truth[k]).reshape(-1, 2, 2).tolist() for k in ("ridge", "hip")}
            refs["apex"] = convert(truth["apex"]).tolist()
            yield uid, photo, roof, g, refs, None
    else:
        ids = set(read(source.SEALED_LINZ)["windows"][area]["buildings"])
        for photo, roof, g, mask, off, height, ground, _, row in linz.reference_roofs(
            (area, "test", ids, CACHE), root=source.WORK / "verification-christchurch"
        ):
            raw, _ = model.fold_retrace.extract(photo, roof, g)

            def classify(lines, mask=mask, off=off, g=g, height=height, ground=ground):
                return (
                    nz.height_labels(
                        np.asarray(lines).reshape(-1, 2, 2), mask, off, g, height, ground
                    )
                    if len(lines)
                    else np.empty(0, int)
                )

            label = classify(raw)
            refs = dict(ridge=raw[label == 1].tolist(), hip=raw[label == 2].tolist(), apex=None)
            yield str(row["building"]), photo, roof, g, refs, classify


def score_area(job):
    region, area = job
    cv2.setNumThreads(1)
    rows = []
    for uid, photo, roof, g, truth, classify in cases(region, area):
        row, _, _ = same_frame(photo, roof, g, truth, region == "Bern", classify)
        rows.append(dict(region=region, area=area, id=str(uid), **row))
    return rows


def main():
    import gzip

    ids = {
        (r["country"], r["id"])
        for r in json.loads(gzip.decompress((REPORT / "per-roof.json.gz").read_bytes()))
    }
    for split in ("train", "validation"):
        for path in (WORK / split).glob("*.npz"):
            region = "Bern" if "bern" in path.stem else "Christchurch"
            with np.load(path) as pack:
                ids |= {(region, str(k)) for k in pack["ids"]}
    sources = {
        "Bern": (source.SEALED_SWISS, "tiles"),
        "Christchurch": (source.SEALED_LINZ, "windows"),
    }
    jobs = [
        (region, key)
        for region, (p, group) in sources.items()
        for key in sorted(read(p)[group])[:2]
    ]
    with ProcessPoolExecutor(4) as workers:
        rows = [r for piece in workers.map(score_area, jobs) for r in piece]
    observed = {(r["region"], r["id"]) for r in rows}
    if ids & observed or len(observed) != len(rows):
        raise ValueError(
            "Additional confirmation overlaps training, validation or the regional test"
        )
    report = dict(
        checkpointSha256=read(model.REGISTRATION)["checkpointSha256"],
        roofs=len(rows),
        areas=jobs,
        selection="First two area IDs per region in the earlier sealed valley survey",
        sources={r: digest(p) for r, (p, _) in sources.items()},
        totals=overall(rows),
        byRegion={r: overall([x for x in rows if x["region"] == r]) for r in sources},
        ids=sorted(k + "/" + v for k, v in observed),
    )
    atomic_json(REPORT / "confirmation.json", report)
    print(len(rows), "independent confirmation roofs", flush=True)


if __name__ == "__main__":
    main()
