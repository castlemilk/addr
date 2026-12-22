"""Reconstruct adjoining crests from the raw surveyed planes and inspect both archived flights."""

import itertools
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely import union_all
from shapely.geometry import LineString, Polygon

from . import drainage_roof_samples as flights
from . import ridge_selection_roofs as data

cases, old = data.cases, data.old


def plane_crests(triangles):
    """Intersect broad descending facets even where a thin survey triangle separates their edges."""
    planes = []
    eave = union_all([Polygon(t[:, :2]) for t in triangles])
    for t in triangles:
        xy = t[:, :2]
        area = Polygon(xy)
        if area.area < 0.35:
            continue
        grade = np.linalg.solve(xy[1:] - xy[0], t[1:, 2] - t[0, 2])
        if np.linalg.norm(grade) < 0.09:
            continue
        planes.append((area, grade, t[0, 2] - grade @ xy[0]))
    paths = []
    for (a, ga, ha), (b, gb, hb) in itertools.combinations(planes, 2):
        if a.distance(b) > 0.13:
            continue
        gradient = ga - gb
        if np.linalg.norm(gradient) < 0.18:
            continue
        n = gradient / np.linalg.norm(gradient)
        u = np.array([-n[1], n[0]])
        if abs(u @ ga) > 0.10:
            continue
        center = (np.array(a.centroid.coords[0]) + b.centroid.coords[0]) * 0.5
        origin = center - (gradient @ center + ha - hb) * gradient / (gradient @ gradient)
        if (ga @ n) * ((np.array(a.centroid.coords[0]) - origin) @ n) >= 0 or (gb @ n) * (
            (np.array(b.centroid.coords[0]) - origin) @ n
        ) >= 0:
            continue
        segment = (
            LineString([origin - 80 * u, origin + 80 * u])
            .intersection(a.buffer(0.075))
            .intersection(b.buffer(0.075))
            .intersection(eave)
        )
        if segment.geom_type != "LineString" or segment.length < 2.0:
            continue
        p = np.array(segment.coords)[[0, -1]]
        paths.append((p, ga, gb))
    return sorted(paths, key=lambda q: -np.linalg.norm(q[0][1] - q[0][0]))


def audit():
    result = old.read(data.PARENT / "recheck/false-join-profiles.json")
    item = next(q for q in result if q["arm"] == "after")
    case = next(
        r for r in cases.existing() if (r["source"], r["peer"]) == (item["source"], item["peer"])
    )
    drawing = next(
        r
        for r in old.corpus.records(data.PARENT / "recheck/drawings.jsonl")
        if (r["source"], r["peer"]) == (item["source"], item["peer"])
    )
    g = case["g"]
    origin = np.array(case["origin"])
    history = {"source": case["source"], "peer": case["peer"], "tile": case["tile"], "fits": {}}
    z = []
    tips = []
    for role, pixels in (
        ("source", drawing["ownedSource"]["after"][item["link"]]),
        ("peer", drawing["after"][item["link"]]["points"]),
    ):
        mesh = np.asarray(cases.meshes(case["tile"])[case[role]])
        crests = plane_crests(mesh)
        if not crests:
            raise ValueError("No bilateral plane crossing on " + role)
        guessed = (np.asarray(pixels) - origin) * [g, -g]
        p, ga, gb = min(
            crests, key=lambda v: LineString(guessed).hausdorff_distance(LineString(v[0]))
        )
        official = cases.surveyed_crests(mesh)["ridge"]
        u = cases.prior.base.unit(p[1] - p[0])
        n = np.array([-u[1], u[0]])
        # Record the near-collinear skinny triangle that can cause edge hashing to miss a fold.
        slivers = []
        for tri in mesh:
            s = Polygon(tri[:, :2])
            sides = np.linalg.norm(np.roll(tri[:, :2], 1, axis=0) - tri[:, :2], axis=1)
            h = 2 * s.area / sides.max()
            if h < 0.08 and sides.max() > 2 and s.distance(LineString(p)) < 0.12:
                slivers.append(float(h))
        history["fits"][role] = dict(
            officialRidges=len(official),
            independentLengthM=float(np.linalg.norm(p[1] - p[0])),
            transverseSlopes=sorted([float(ga @ n), float(gb @ n)]),
            parallelGrade=float(u @ ga),
            endpointErrorsM=np.minimum(
                np.linalg.norm(guessed - p[0], axis=1), np.linalg.norm(guessed - p[1], axis=1)
            ).tolist(),
            hausdorffM=LineString(guessed).hausdorff_distance(LineString(p)),
            sliverAltitudesM=slivers,
            nativePoints=(p / [g, -g] + origin).tolist(),
        )
        tips.append(p)
        z.append(mesh)
    gaps = np.linalg.norm(tips[0][:, None] - tips[1][None, :], axis=2)
    indices = np.unravel_index(gaps.argmin(), gaps.shape)
    heights = [
        cases.seam_height((p if i == 0 else p[::-1]) * [1.0, -1.0], mesh, np.zeros(2))
        for p, i, mesh in zip(tips, indices, z, strict=True)
    ]
    history.update(
        independentSeamGapM=float(gaps.min()),
        independentHeightGapM=float(abs(heights[0] - heights[1])),
        flightPhotos=[],
    )
    spec = data.data.native.source.bank.source_sets()[case["tile"]]
    for prefix, file, year in (
        ("primary", case["photo"], spec["year"]),
        ("second", flights.WORK / "second" / (case["tile"] + ".tif"), spec["secondYear"]),
    ):
        data.data.native.source.bank.aerial.survey.verify(Path(file), spec[prefix])
        with rasterio.open(file) as tile:
            win = Window(*case["window"])
            im = Image.fromarray(tile.read((1, 2, 3), window=win).transpose(1, 2, 0))
            dest = data.OUT / ("flagged-join-" + prefix + ".png")
            im.save(dest)
            history["flightPhotos"].append(
                dict(
                    year=year,
                    sha256=data.sha(dest),
                    sourceSha256=spec[prefix]["sha256"],
                    sourceURL=spec[prefix].get("url"),
                    window=case["window"],
                )
            )
    old.corpus.save(data.OUT / "flagged-join.json", history)
    print(history, flush=True)


if __name__ == "__main__":
    audit()
