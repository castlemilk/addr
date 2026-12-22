"""Freeze paired aerial crops on previously unused roofs with small rectangular returns."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from .. import roof_cover_optics, roof_end_surfaces
from . import drainage_roof_samples as aerial
from .evaluate_roof_end_surfaces import OUT, survey_plane
from .score_stepped_roofs import outline
from .small_eave_returns import digest, read, write

WORK = Path(".run/cover-continuation")
REGIONS = {
    "development": (
        "aarau",
        "biel",
        "luzern",
        "spiez",
        "baden",
        "burgdorf",
        "fribourg",
        "schaffhausen",
        "stgallen",
        "line-baden-confirm",
        "line-baden-west",
        "pitch-baden",
        "choice-train-luzern",
        "choice-train-schaffhausen",
        "choice-train-fribourg",
    ),
    "heldout": (
        "delemont",
        "frauenfeld",
        "neuchatel",
        "winterthur",
        "zug",
        "uster",
        "basel",
        "line-basel-west",
        "line-basel-confirm",
        "line-uster-west",
        "line-uster-confirm",
        "pitch-uster",
        "pitch-basel",
        "choice-train-delemont",
    ),
}


def source_sets():
    base = aerial.REPORT
    files = [
        base / "sources.json",
        base / "shadow-valleys/sources.json",
        base / "shadow-valleys/real-flight-sources.json",
        base.parent / "roof-line-field/fresh-sources.json",
        base.parent / "roof-line-field/confirmation-sources.json",
        base.parent / "pitch-junctions-v2/fresh-sources.json",
        base.parent / "valley-endpoint-choice/train-sources.json",
    ]
    return {tile: source for file in files for tile, source in read(file).items()}


def previous_roofs():
    ids = set()
    for root in (aerial.WORK, Path(".run/rear-returns-v2"), Path(".run/roof-line-field")):
        for path in root.glob("*/inputs.json"):
            for row in read(path):
                if isinstance(row, dict) and "id" in row:
                    ids.add(row["id"])
    return ids


def prepare_tile(job, *, excluded, work=WORK, simplify_m=1.10, second_folder=None, select=None):
    cv2.setNumThreads(1)
    split, region, tile, source = job
    dest = work / split / region
    dest.mkdir(parents=True, exist_ok=True)
    folder = Path(source["folder"])
    mesh_file = folder / (tile + ".roofs.json")
    seal = read(folder / "survey-partitions.json")
    if (
        seal["source"] != source["survey"]["sha256"]
        or digest(mesh_file) != seal["partitions"][tile]
    ):
        raise ValueError("Survey or partition changed")
    original = folder / (tile + ".tif")
    other = (second_folder or aerial.WORK / "second") / original.name
    aerial.survey.verify(original, source["primary"])
    aerial.survey.verify(other, source["second"])
    g = aerial.G
    rows, answers = [], {}
    with rasterio.open(original) as primary, rasterio.open(other) as secondary:
        if (
            primary.shape != (10000, 10000)
            or primary.shape != secondary.shape
            or primary.transform != secondary.transform
        ):
            raise ValueError("Paired tiles use different frames")
        for uid, raw in read(mesh_file):
            if uid in excluded or len(raw) > 240:
                continue
            tri = np.asarray(raw)
            # Standard cohorts are enrolled from the outer XY geometry alone.
            # The separate mixed-surface challenge supplies an explicit selector below.
            ring = union_all([Polygon(t[:, :2]) for t in tri])
            if ring.geom_type != "Polygon" or not ring.is_valid or not 45 < ring.area < 750:
                continue
            seed = ring.simplify(simplify_m, preserve_topology=True)
            if next(roof_end_surfaces.projections(seed, 1), None) is None:
                continue
            if select is not None and not select(seed, tri):
                continue
            xy = np.asarray(ring.exterior.coords)
            if not ((xy > 6) & (xy < 994)).all() or max(np.ptp(xy, axis=0)) > 48:
                continue
            lo = np.floor((np.array([xy[:, 0].min(), 1000 - xy[:, 1].max()]) - 5) / g)
            hi = np.ceil((np.array([xy[:, 0].max(), 1000 - xy[:, 1].min()]) + 5) / g)
            width, height = (hi - lo).astype(int)
            window = Window(*(lo * g * 10), width * g * 10, height * g * 10)
            arrays = [
                np.moveaxis(
                    r.read(
                        (1, 2, 3),
                        window=window,
                        out_shape=(3, height, width),
                        resampling=Resampling.average,
                    ),
                    0,
                    2,
                )
                for r in (primary, secondary)
            ]
            paired, meta = aerial.register(*arrays, g)
            if not meta["accepted"]:
                rows.append(dict(id=uid, pair=meta))
                continue
            im = Image.fromarray(arrays[0])
            origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
            rim = affine_transform(ring, [1 / g, 0, 0, -1 / g, *origin])
            origin += aerial.register_eaves(im, rim, g)
            roof = affine_transform(seed, [1 / g, 0, 0, -1 / g, *origin])
            file, peer = dest / (uid + ".png"), dest / (uid + "-paired.png")
            im.save(file)
            paired.save(peer)
            rows.append(
                dict(
                    id=uid,
                    tile=tile,
                    g=g,
                    photo=digest(file),
                    pair={**meta, "sha256": digest(peer)},
                    **outline(roof),
                )
            )
            answers[uid] = dict(pixelOrigin=origin.tolist(), mesh=raw)
    write(dest / "inputs.json", rows)
    write(dest / "answers.json", answers)
    return region, len(rows), len(answers)


def prepare():
    excluded = previous_roofs()
    sources = source_sets()
    jobs = [
        (split, region, tile, source)
        for split, regions in REGIONS.items()
        for region in regions
        for tile, source in sources.items()
        if Path(source["folder"]).name == region
    ]
    if len(jobs) != sum(map(len, REGIONS.values())):
        raise ValueError("Each reserved region needs its original survey and both aerials")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(partial(prepare_tile, excluded=excluded), jobs):
            print(*row, flush=True)


def decisions(im, views, corners, g):
    photos = [im, *views]
    earlier = roof_end_surfaces.paired_observations(photos, corners, g, strict_only=True)
    later = roof_end_surfaces.paired_observations(photos, corners, g)
    return dict(
        before=bool(earlier),
        after=bool(later),
        evidence=[o.get("evidence", "two clear sides") for o in later or []],
    )


def diagnostic():
    records = []
    for item in read(OUT / "paired-survey.json")["returns"]:
        region, uid = item["group"], item["roof"]
        folder = aerial.WORK / region
        row = next(r for r in read(folder / "inputs.json") if r["id"] == uid)
        photos = Path(".run/rear-returns-v2/confirmation") if region == "replay84" else folder
        im, views = aerial.photographs(photos, row)
        result = decisions(im, views, np.array(item["corners"]), row["g"])
        if result["before"] != item["inferredSinglePlane"]:
            raise ValueError("The earlier result differs from the published drawing")
        records.append(
            dict(
                roof=uid,
                region=region,
                corners=item["corners"],
                onePlane=item["onePlane"],
                surveyUsable=item["surveyUsable"],
                **result,
            )
        )
    return records, {}


def score_batch(split):
    records, seals, seen = [], {}, set()
    excluded = previous_roofs()
    for other, regions in REGIONS.items():
        if other != split:
            for region in regions:
                excluded.update(r["id"] for r in read(WORK / other / region / "inputs.json"))
    for region in REGIONS[split]:
        folder = WORK / split / region
        rows = read(folder / "inputs.json")
        pending = []
        for row in rows:
            uid = row["id"]
            if uid in seen or uid in excluded:
                raise ValueError(f"Roof repeated across sample sets: {uid}")
            seen.add(uid)
            if not row["pair"]["accepted"]:
                continue
            im, views = aerial.photographs(folder, row)
            shape = Polygon(row["ring"], row["holes"])
            for corners in roof_end_surfaces.projections(shape, row["g"]):
                pending.append((uid, corners, row["g"], decisions(im, views, corners, row["g"])))
        answers = read(folder / "answers.json")
        for uid, corners, g, result in pending:
            answer = answers[uid]
            label = survey_plane(corners, np.asarray(answer["mesh"]), g, answer)
            records.append(
                dict(roof=uid, region=region, corners=corners.tolist(), **label, **result)
            )
        seals[region] = dict(
            roofs=len(rows),
            paired=sum(r["pair"]["accepted"] for r in rows),
            inputs=digest(folder / "inputs.json"),
            answers=digest(folder / "answers.json"),
        )
    return records, seals


def report(split):
    rows, regions = diagnostic() if split == "diagnostic" else score_batch(split)
    counts = {}
    for run in ("before", "after"):
        scored = [r for r in rows if r["surveyUsable"]]
        tally = Counter((r["onePlane"], r[run]) for r in scored)
        counts[run] = dict(
            detected=tally[True, True],
            missed=tally[True, False],
            falseSinglePlane=tally[False, True],
            mixedLeftAlone=tally[False, False],
        )
    engines = {
        Path(m.__file__).name: digest(Path(m.__file__))
        for m in (roof_cover_optics, roof_end_surfaces)
    }
    result = dict(
        split=split,
        model=roof_end_surfaces.VERSION,
        baseline="single-plane-attachments-v1",
        counts=counts,
        eligibleRoofs=len(set(r["roof"] for r in rows)),
        regions=regions,
        engines=engines,
        rows=rows,
    )
    path = OUT / ("v2-" + split + ".json")
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(split, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "diagnostic", *REGIONS))
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        report(stage)
