"""Compare aerial face pitches with independent surveyed triangles on the reserved tiles."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from shapely.geometry import Polygon

from .. import direct_valleys
from ..scene_training import atomic_json
from . import evaluate_roof_joint_topology as run
from .prepare_parallel_folds import saved


def grade(tile):
    labels = run.first.fit.labels
    frozen = {r["id"]: r for r in saved(run.WORK / f"sealed-{run.roster.FRESH}-{tile}.json.gz")}
    rows = []
    with run.roster.context(run.roster.FRESH) as key:
        folder, manifest, _ = run.roster.frames.roster.files(key)
        spec = json.loads(manifest.read_bytes())["tiles"][tile]
        for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(folder, tile, spec):
            if uid not in frozen:
                continue
            row = frozen[uid]
            if run.first.old.run.batch.fingerprint(im, roof, g) != row["input"]:
                raise ValueError("Different image registration for pitch")
            _, origin, step = direct_valleys.roof_chip(im, roof, g)
            size = 64
            xy = labels.chip_xy(origin, step, size)
            z, grad = labels.measured_surface(origin, step, size, g, shift, tri)
            surveyed = np.degrees(np.arctan(np.linalg.norm(grad, axis=-1)))
            valid = (
                np.isfinite(z)
                & np.isfinite(surveyed)
                & shapely.contains_xy(roof, xy[..., 0], xy[..., 1])
            )
            cell = (step * g * direct_valleys.SIDE / size) ** 2
            error = {}
            for v in (run.BASE, run.NEW):
                slope = np.full(valid.shape, np.nan)
                for face in row[v]["roofFaces"]:
                    if face.get("slopeDeg") is not None:
                        used = shapely.contains_xy(
                            Polygon(face["ring"], face["holes"]), xy[..., 0], xy[..., 1]
                        )
                        slope[used] = face["slopeDeg"]
                error[v] = np.where(valid, np.abs(slope - surveyed), np.nan)
            both = np.isfinite(error[run.BASE]) & np.isfinite(error[run.NEW])
            r = dict(id=uid, surveyedM2=valid.sum() * cell, commonM2=both.sum() * cell)
            for v, d in error.items():
                r[v] = dict(
                    coveredM2=np.isfinite(d).sum() * cell,
                    absDegreeM2=np.nansum(d) * cell,
                    commonAbsDegreeM2=d[both].sum() * cell,
                )
            rows.append(r)
    if len(rows) != len(frozen):
        raise ValueError("Pitch check missed a roof")
    return rows


def main():
    run.verify()
    with ProcessPoolExecutor(4, initializer=run.first.old.run.train.dev.init) as pool:
        rows = [r for batch in pool.map(grade, run.roster.TILES) for r in batch]
    total = sum(r["surveyedM2"] for r in rows)
    common = sum(r["commonM2"] for r in rows)
    summary = {}
    for v in (run.BASE, run.NEW):
        area = sum(r[v]["coveredM2"] for r in rows)
        error = sum(r[v]["absDegreeM2"] for r in rows)
        same = sum(r[v]["commonAbsDegreeM2"] for r in rows)
        summary[v] = dict(
            coveredM2=round(area, 2),
            coveragePct=round(100 * area / total, 2),
            meanAbsErrorDeg=round(error / area, 3) if area else None,
            commonMeanAbsErrorDeg=round(same / common, 3) if common else None,
        )
    atomic_json(
        run.OUT / "pitch.json",
        dict(
            roofs=len(rows),
            surveyedM2=round(total, 2),
            commonM2=round(common, 2),
            policies=summary,
            drawings=run.model.DIGEST(run.OUT / "drawings.json.gz"),
            scoring=run.model.DIGEST(__file__),
        ),
    )
    print("Pitch comparison", summary, flush=True)


if __name__ == "__main__":
    main()
