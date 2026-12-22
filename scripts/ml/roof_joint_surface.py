"""Fit adjoining roof planes to one set of relative heights and derive their crease network."""

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.linalg import block_diag, null_space
from shapely.geometry import Point, Polygon

from . import roof_segment_model as segment


@dataclass
class Surface:
    faces: list
    edges: list
    centres: np.ndarray
    planes: np.ndarray
    unconstrained: np.ndarray
    steps: set
    residuals: list


def metric_faces(graph, evidence):
    def metric(points):
        return (np.asarray(points) - evidence.origin) * evidence.g

    return [
        shapely.set_precision(
            Polygon(metric(f["ring"]), [metric(r) for r in f.get("holes", [])]), 1e-6
        )
        for f in graph["roofFaces"]
    ]


def values(plane, centre, xy):
    return (xy - centre) @ plane[:2] + plane[2]


def fit(faces, e, prior=None):
    """Eliminate the equality constraints at both ends of every continuous shared edge."""
    if (
        not faces
        or len(faces) > 48
        or any(f.is_empty or f.geom_type != "Polygon" or not f.is_valid for f in faces)
    ):
        return None
    centres = np.array([f.centroid.coords[0] for f in faces])
    blocks, rhs, samples = [], [], []
    for i, (f, centre) in enumerate(zip(faces, centres, strict=True)):
        inside = shapely.contains_xy(f, *e.xy.T)
        if not inside.any():
            inside[np.argmin(np.linalg.norm(e.xy - f.representative_point().coords[0], axis=1))] = (
                True
            )
        xy = e.xy[inside]
        a = np.column_stack((xy - centre, np.ones(len(xy))))
        z = e.z[inside]
        grad = np.median(e.normals[inside], axis=0)
        # Use normal observations as well as relative height. Small faces still receive
        # independent data, while a crowded sample grid cannot dominate its neighbours.
        normal_weight = 2.5
        area_weight = np.clip(np.sqrt(f.area), 1, 9)
        h = a.T @ a / len(a) + np.diag([normal_weight, normal_weight, 1e-5])
        b = a.T @ z / len(a) + normal_weight * np.r_[grad, 0.0]
        if prior is not None:
            # An image-fitted wing supplies its own slope prior. Adjoining planes must
            # still agree at their shared vertices after taking local evidence into account.
            h += np.diag([2.0, 2.0, 0.35])
            b += np.r_[2 * prior[i, :2], 0.35 * (prior[i, :2] @ centre + prior[i, 2])]
        blocks.append(h * area_weight)
        rhs.append(b * area_weight)
        samples.append(inside)
    raw = np.array([np.linalg.solve(h, b) for h, b in zip(blocks, rhs, strict=True)])
    edges = list(segment.fold_spans(faces, 1.0))
    constraints = []
    steps = set()
    for k, (i, j, p) in enumerate(edges):
        discrepancy = values(raw[i], centres[i], p) - values(raw[j], centres[j], p)
        # A persistent same-signed offset is compatible with two different roof levels.
        # Preserve the plan boundary and abstain from treating a suspected step as a fold.
        if (
            prior is None
            and np.min(abs(discrepancy)) > 0.9
            and np.prod(discrepancy) > 0
            and min(faces[i].area, faces[j].area) > 3
        ):
            steps.add(k)
            continue
        for point in p:
            c = np.zeros((len(faces), 3))
            c[i] = np.r_[point - centres[i], 1]
            c[j] = -np.r_[point - centres[j], 1]
            constraints.append(c.ravel())
    if constraints:
        basis = null_space(np.array(constraints), rcond=1e-9)
        h = block_diag(*blocks)
        beta = basis @ np.linalg.solve(basis.T @ h @ basis, basis.T @ np.concatenate(rhs))
        beta = beta.reshape(-1, 3)
    else:
        beta = raw
    herr, graderr = [], []
    for b, centre, used in zip(beta, centres, samples, strict=True):
        herr.extend(abs(values(b, centre, e.xy[used]) - e.z[used]))
        graderr.extend(np.linalg.norm(b[:2] - e.normals[used], axis=1))
    mismatch = max(
        (
            max(abs(values(beta[i], centres[i], p) - values(beta[j], centres[j], p)))
            for k, (i, j, p) in enumerate(edges)
            if k not in steps
        ),
        default=0.0,
    )
    if not np.isfinite(beta).all() or mismatch > 0.015:
        return None
    residuals = [
        np.mean(herr),
        np.quantile(herr, 0.9),
        np.mean(graderr),
        np.quantile(graderr, 0.9),
        mismatch,
    ]
    return Surface(faces, edges, centres, beta, raw, steps, residuals)


def roles(surface, e, field, optical):
    out = []
    photo = optical["lines"]
    for index, (i, j, p) in enumerate(surface.edges):
        u = p[1] - p[0]
        length = np.linalg.norm(u)
        u = u / length
        normal = np.array([-u[1], u[0]])
        if not surface.faces[i].covers(Point(p.mean(0) + normal * min(1e-4, length * 0.001))):
            normal = -normal
        a, b = surface.planes[[i, j], :2]
        first, second = float(a @ normal), float(-b @ normal)
        grade = abs(float((a + b) @ u) / 2)
        xy = p / e.g + e.origin
        evidence = segment.evidence(xy, field, e.g, photo)
        convex = max(0.0, min(-first, -second))
        concave = max(0.0, min(first, second))
        kink = abs(first + second)
        kind = "unclassified"
        if index not in surface.steps and length >= 0.65:
            if concave >= 0.032:
                kind = "valley"
            elif convex >= 0.032:
                kind = "hip" if grade > 0.10 else "ridge"
        out.append(
            dict(
                i=i,
                j=j,
                p=p,
                kind=kind,
                grade=grade,
                convex=convex,
                concave=concave,
                kink=kink,
                evidence=evidence,
                step=index in surface.steps,
            )
        )
    return out


def summits(surface, edges, e, field):
    """A supported maximum can be the end of a gable ridge or the top of several hips."""
    nodes = {}
    for r in edges:
        for t, other in ((r["p"][0], r["p"][1]), (r["p"][1], r["p"][0])):
            nodes.setdefault(tuple(t.round(5)), []).append((r, other))
    peaks = []
    for key, attached in nodes.items():
        p = np.asarray(key)
        crests = [(r, q) for r, q in attached if r["kind"] in ("ridge", "hip")]
        if not crests or any(r["step"] for r, _ in attached):
            continue
        along = [(q - p) / max(1e-8, np.linalg.norm(q - p)) for _, q in crests]
        if (
            len(crests) == 2
            and abs(along[0] @ along[1]) > 0.985
            and crests[0][0]["kind"] == crests[1][0]["kind"]
        ):
            continue
        inside = e.roof.boundary.distance(Point(p)) > 0.08
        if len(crests) == 1 and (inside or crests[0][0]["kind"] != "ridge"):
            continue
        faces = sorted({j for r, _ in attached for j in (r["i"], r["j"])})
        # Check rays into each incident face around the vertex, including the
        # roof margin. They veto an apparent crest endpoint that climbs farther.
        uphill = []
        for i in faces:
            face = surface.faces[i]
            for ring in [face.exterior, *face.interiors]:
                xy = np.asarray(ring.coords[:-1])
                j = np.argmin(np.linalg.norm(xy - p, axis=1))
                if np.linalg.norm(xy[j] - p) > 0.035:
                    continue
                for end in (xy[j - 1], xy[(j + 1) % len(xy)]):
                    d = end - p
                    uphill.append(surface.planes[i, :2] @ d / max(1e-8, np.linalg.norm(d)))
        if not uphill or max(uphill) > 0.105:
            continue
        if len(crests) == 1 and max(uphill) > 0.06:
            continue
        height = np.mean([values(surface.planes[i], surface.centres[i], p) for i in faces])
        xy = p / e.g + e.origin
        peaks.append(
            dict(
                id=f"apex-{len(peaks) + 1}",
                point=xy.round(6).tolist(),
                relativeHeightM=round(float(height), 3),
                score=round(float(field.at(6, xy[None])[0]), 4),
            )
        )
    return peaks


def drawing(surface, edges, e, field):
    def loc(ring):
        return (np.asarray(ring.coords[:-1]) / e.g + e.origin).round(6).tolist()

    faces = []
    for i, (f, b, centre) in enumerate(
        zip(surface.faces, surface.planes, surface.centres, strict=True)
    ):
        faces.append(
            dict(
                id=f"face-{i + 1}",
                ring=loc(f.exterior),
                holes=[loc(h) for h in f.interiors],
                areaM2=round(f.area, 3),
                slopeDeg=round(float(np.degrees(np.arctan(np.linalg.norm(b[:2])))), 2),
                planeGradient=b[:2].round(6).tolist(),
                heightReferencePixel=(centre / e.g + e.origin).round(6).tolist(),
                relativeHeightM=round(float(b[2]), 5),
            )
        )
    lines, seams = [], []
    for k, row in enumerate(edges):
        kind = row["kind"]
        known = kind in ("ridge", "hip", "valley")
        score = max(row["concave"], row["convex"]) if known else 0.0
        edge = dict(
            id=f"fold-{k + 1}",
            kind=kind,
            points=(row["p"] / e.g + e.origin).round(6).tolist(),
            faces=[f"face-{row['i'] + 1}", f"face-{row['j'] + 1}"],
            score=round(float(np.clip(score, 0, 1)), 4),
        )
        if row["step"]:
            edge["possibleStep"] = True
        (lines if known else seams).append(edge)
    return dict(
        roofFaces=faces,
        lines=lines,
        visibleSeams=seams,
        apexes=summits(surface, edges, e, field),
        faceAudit=dict(openFolds=0, uncertainBoundaries=len(seams), status="candidate"),
    )


def merge_weak(surface, edges):
    owner = list(range(len(surface.faces)))
    sizes = [1] * len(owner)
    for r in sorted(edges, key=lambda q: q["kink"]):
        a, b = owner[r["i"]], owner[r["j"]]
        if (
            a == b
            or sizes[a] + sizes[b] > 4
            or r["step"]
            or r["kink"] > 0.11
            or max(r["evidence"][6:9]) > 0.46
        ):
            continue
        # Test the original independent plane estimates as well as the fitted hinge.
        if (
            np.linalg.norm(surface.unconstrained[r["i"], :2] - surface.unconstrained[r["j"], :2])
            > 0.23
        ):
            continue
        owner = [a if k == b else k for k in owner]
        sizes[a] += sizes[b]
    if len(set(owner)) == len(owner):
        return []
    shapes = [
        shapely.union_all([p for j, p in enumerate(surface.faces) if owner[j] == k], grid_size=1e-6)
        for k in sorted(set(owner))
    ]
    return shapes if all(p.geom_type == "Polygon" and p.is_valid for p in shapes) else []
