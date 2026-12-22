"""Collect survey junctions and false aerial creases on single measured planes for the next fit."""

from collections import Counter

import numpy as np
from shapely.geometry import Point, Polygon

from .evaluate_roof_end_surfaces import survey_plane
from .small_eave_returns import write
from .swiss_valley_labels import classify
from .terrace_rim_learning import reference_pairs
from .train_intersecting_pitches import splits
from .train_valley_plane_context import OUT, recorded


def cross_section(points, row):
    """Inspect a 90 cm strip across an aerial line using the upper surveyed surface."""
    g = row["metresPerPixel"]
    info = row["survey"]
    mesh = np.asarray(info["triangles"])
    line = np.asarray(points, dtype=float)
    direction = line[1] - line[0]
    size = np.linalg.norm(direction)
    if size * g < 0.20:
        return {"surveyUsable": False}
    side = direction[::-1] * [-1, 1] * (0.45 / (size * g))
    corners = np.array([line[0] + side, line[1] + side, line[1] - side, line[0] - side])
    plane = survey_plane(corners, mesh, g, info)
    labels = {-1: "uncertain", 0: "other", 1: "valley", 2: "step"}
    projected = (line[None] - info["pixelOrigin"]) * [g, -g]
    return {**plane, "acrossWidthM": 0.90, "meshProfile": labels[classify(projected, mesh)[0]]}


def collect():
    examples = []
    single_plane = []
    counts = Counter()
    original_drawings = {r["id"]: r for r in recorded("train") if "error" not in r}
    for row in splits()["train"]:
        g = row["metresPerPixel"]
        drawing = original_drawings.get(row["id"])
        if drawing and drawing["indices"]:
            paths = np.asarray(drawing["lines"])[drawing["indices"]]
            matches = reference_pairs(paths, drawing["ref"]).any(axis=1)
            for path in paths[~matches] / g:
                section = cross_section(path, row)
                if section.get("onePlane") and section["meshProfile"] == "other":
                    single_plane.append(
                        dict(
                            roof=row["id"],
                            area=row["spatialGroup"],
                            image=row["image"]["sha256"],
                            mesh=row["survey"]["sourceMeshSha256"],
                            metresPerPixel=g,
                            points=path.tolist(),
                            section=section,
                        )
                    )
        shell = Polygon(row["eave"]["ring"], row["eave"]["holes"])
        folds = [
            (i, q["kind"], np.asarray(q["points"], float))
            for i, q in enumerate(row["internalLines"])
            if np.shape(q["points"]) == (2, 2)
        ]
        for index, kind, target in folds:
            if kind != "valley":
                continue
            ends = []
            for tip in target:
                at_eave = shell.boundary.distance(Point(tip)) * g <= 0.25
                incident = []
                for i, role, points in folds:
                    if i == index or role not in ("ridge", "hip", "terrace-step", "valley"):
                        continue
                    # Keep true neighbouring folds at this endpoint, including short returns.
                    gap = np.linalg.norm(points - tip, axis=1).min() * g
                    if gap <= 0.25:
                        incident.append(
                            dict(
                                index=i,
                                role=role,
                                points=points.tolist(),
                                gapM=round(float(gap), 3),
                            )
                        )
                ends.append(dict(atEave=at_eave, incident=incident))
            roles = {q["role"] for end in ends for q in end["incident"]}
            if not roles:
                continue
            counts.update(roles)
            examples.append(
                dict(
                    roof=row["id"],
                    area=row["spatialGroup"],
                    image=row["image"]["sha256"],
                    peer=(row.get("registeredPhoto") or {}).get("sha256"),
                    metresPerPixel=g,
                    valleyIndex=index,
                    points=target.tolist(),
                    ends=ends,
                )
            )
    OUT.mkdir(exist_ok=True, parents=True)
    info = dict(
        split="train",
        coordinates="native image pixels",
        incidenceToleranceM=0.25,
        roofs=len({r["roof"] for r in examples}),
        valleys=len(examples),
        withAdjacentRole=counts,
        singlePlaneFalseLines=len(single_plane),
        singlePlaneRoofs=len({r["roof"] for r in single_plane}),
        samePlaneExamples=single_plane,
        examples=examples,
    )
    write(OUT / "training-junction-pairs.json", info)
    print({k: v for k, v in info.items() if k not in ("examples", "samePlaneExamples")})


if __name__ == "__main__":
    collect()
