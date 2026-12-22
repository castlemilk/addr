"""End-to-end scoring on complete held-out Bern roofs, including surveyed valleys the RGB detector never proposed."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from shapely import line_merge, union_all
from shapely.affinity import affine_transform, translate
from shapely.geometry import LineString, Polygon

from .. import fold_retrace as model
from .. import fold_valleys
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import swiss_valley_labels as survey
from .train_valleys import register_eaves


def surveyed_valleys(triangles):
    """Intersect adjoining digitised faces at their actual shared edges before seeing the RGB."""
    faces = defaultdict(list)
    for triangle in triangles:
        for i in range(3):
            a, b, c = triangle[i], triangle[(i + 1) % 3], triangle[(i + 2) % 3]
            if tuple(a[:2]) > tuple(b[:2]):
                a, b = b, a
            along = b[:2] - a[:2]
            length = np.linalg.norm(along)
            if length < 0.2:
                continue
            u = along / length
            cross = c[:2] - a[:2]
            normal_distance = u[0] * cross[1] - u[1] * cross[0]
            if abs(normal_distance) < 0.08:
                continue
            rise = c[2] - a[2] - (cross @ u) * (b[2] - a[2]) / length
            if rise / abs(normal_distance) > 0.08:
                faces[(tuple(a[:2]), tuple(b[:2]))].append(
                    (np.sign(normal_distance), np.array([a[2], b[2]]))
                )
    lines, elevations = [], []
    for ends, sides in faces.items():
        pairs = [
            (a + b) / 2
            for sa, a in sides
            for sb, b in sides
            if sa > 0 > sb and abs(a - b).max() < 0.15
        ]
        if pairs:
            lines.append(ends)
            elevations.append(max(pairs, key=np.mean))
    if not lines:
        return []
    lines, elevations = np.asarray(lines), np.asarray(elevations)
    t = np.array([0.25, 0.50, 0.75])
    xy = lines[:, :1] + (lines[:, 1:] - lines[:, :1]) * t[None, :, None]
    z, _ = survey.roof_heights(xy, triangles)
    measured = elevations[:, :1] + (elevations[:, 1:] - elevations[:, :1]) * t[None, :]
    keep = (abs(z - measured) < 0.18).all(axis=1)
    if not keep.any():
        return []
    geometry = line_merge(union_all([LineString(p) for p in lines[keep]]))
    result = []
    for part in getattr(geometry, "geoms", (geometry,)):
        if part.geom_type != "LineString":
            continue
        # Merge collinear triangle subdivisions and preserve genuine changes of direction.
        pts = np.asarray(part.simplify(0.04).coords)
        result.extend(
            [a.tolist(), b.tolist()]
            for a, b in zip(pts[:-1], pts[1:], strict=True)
            if np.linalg.norm(a - b) >= 1.7
        )
    return result


def tile_result(folder, key, spec):
    cv2.setNumThreads(1)
    photo_path = folder / (key + ".tif")
    survey.verify(photo_path, spec)
    size = 4238
    gsd = 1000 / size
    with rasterio.open(photo_path) as src:
        photo = Image.fromarray(
            np.moveaxis(
                src.read((1, 2, 3), out_shape=(3, size, size), resampling=Resampling.average), 0, 2
            )
        )
    rows = []
    for building, raw in json.loads((folder / (key + ".roofs.json")).read_bytes()):
        tri = np.asarray(raw)
        roof = union_all([Polygon(t[:, :2]) for t in tri])
        if roof.geom_type != "Polygon" or not roof.is_valid or not 35 <= roof.area <= 1600:
            continue
        refs = surveyed_valleys(tri)
        poly = affine_transform(roof, [1 / gsd, 0, 0, -1 / gsd, -0.5, size - 0.5])
        shift = register_eaves(photo, poly, gsd)
        poly = translate(poly, xoff=shift[0], yoff=shift[1])
        row = {"building": building, "surveyedValleys": len(refs)}
        for label, specialist in (("before", False), ("after", True)):
            trace = model.predict(photo, poly, gsd, specialist=specialist, branches=False)
            points = [r["points"] for r in trace["lines"] if r["kind"] == "valley"]
            typed = np.asarray(points).reshape(-1, 2, 2)
            world = (typed - shift + 0.5) * gsd
            world[:, :, 1] = 1000 - world[:, :, 1]
            pairs = line_match_pairs(refs, world.tolist())
            matched = {j for _, j in pairs}
            extra = np.array([p for i, p in enumerate(world) if i not in matched]).reshape(-1, 2, 2)
            kinds = survey.classify(extra, tri) if len(extra) else np.empty(0, int)
            row[label] = {
                "matched": len(pairs),
                "missed": len(refs) - len(pairs),
                "drawn": len(world),
                "unmatched": len(extra),
                "confirmedFalsePositives": int(np.isin(kinds, [0, 2]).sum()),
                "confirmedSteps": int((kinds == 2).sum()),
                "unmatchedOnTrough": int((kinds == 1).sum()),
                "unresolved": int((kinds < 0).sum()),
            }
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(".run/valleys-v2"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/mooroolbark-residential/valley-training/heldout-roofs.json"),
    )
    args = parser.parse_args()
    report = json.loads(fold_valleys.WEIGHTS.with_suffix(".json").read_bytes())
    if hashlib.sha256(fold_valleys.WEIGHTS.read_bytes()).hexdigest() != report["checkpointSha256"]:
        raise ValueError("Freeze the model before opening the test tile")
    survey.ensure_partitions(args.folder)
    manifest = json.loads(survey.MANIFEST.read_bytes())
    rows = [
        r
        for k, s in manifest["tiles"].items()
        if s["split"] == "test"
        for r in tile_result(args.folder, k, s)
    ]
    summary = {v: dict(sum((Counter(r[v]) for r in rows), Counter())) for v in ("before", "after")}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    atomic_json(
        args.out,
        {
            "checkpointSha256": report["checkpointSha256"],
            "roofs": len(rows),
            "roofsWithSurveyedValleys": sum(r["surveyedValleys"] > 0 for r in rows),
            "referenceValleys": sum(r["surveyedValleys"] for r in rows),
            "totals": summary,
            "perRoof": rows,
        },
    )
    print(len(rows), sum(r["surveyedValleys"] for r in rows), summary)
