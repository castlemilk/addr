"""Select one aerial roof layout using its faces, creases, and summits together."""

import json
from functools import lru_cache

import numpy as np

from . import roof_join_network as joins
from . import roof_joint_surface as physical
from . import roof_valley_face_quality as parent

plane = joins.plane
VERSION = "roof-joint-topology-v40"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
DIGEST = parent.DIGEST
TASKS = ("faces", "ridge", "hip", "valley", "apex")
FAMILIES = (
    "previous",
    "junctions",
    "corroborated",
    "relabel",
    "merge",
    "observed",
    "restored",
    "single",
    "gable",
    "hipped",
    "wings",
    "ridge-axis",
    "hip-axis",
    "crossed-wings",
)


def parent_drawing(im, roof, g, field, earlier, graph):
    cut = parent.parent.complete(im, roof, g, graph, earlier, field)
    return parent.complete(im, roof, g, field, cut, earlier)


def guide_wings(e, optical):
    raw = [r for r in optical["lines"] if r["kind"] == "ridge"]
    raw.sort(
        key=lambda r: -np.linalg.norm(np.diff(r["points"], axis=0)) * (0.55 + r.get("score", 0.4))
    )
    seeds = []
    for r in raw:
        p = (np.asarray(r["points"]) - e.origin) * e.g
        delta = p[1] - p[0]
        length = np.linalg.norm(delta)
        if length < 1.5:
            continue
        u = delta / length
        n = np.array([-u[1], u[0]])
        centre = p.mean(0)
        if any(abs(u @ other) > 0.975 and abs((centre - c) @ n) < 0.9 for other, c, _, _ in seeds):
            continue
        # The observed ridge sets position and bearing. Gable and hipped ends
        # give different closures of the same ridge and compete as whole roofs.
        sides = np.stack((np.r_[n, -n @ centre], np.r_[-n, n @ centre]))
        caps = np.stack((np.r_[u, -u @ p[0]], np.r_[-u, u @ p[1]]))
        tent = np.vstack((sides, caps))
        seeds.append((u, centre, length, tent))
        yield "ridge-axis", sides, [(0, 1)]
        yield "hip-axis", tent, [(0, 1, 2, 3)]
        if len(seeds) == 3:
            break
    for k, (u, c, size, tent) in enumerate(seeds):
        for v, d, other, wing in seeds[k + 1 :]:
            if abs(u @ v) > 0.86 or np.linalg.norm(d - c) > 0.65 * (size + other) + 5:
                continue
            planes = np.vstack((tent, wing))
            # Preserve the measured direction of the lower/higher wing from RGB-relative height.
            i, j = [np.argmin(np.linalg.norm(e.xy - t, axis=1)) for t in (c, d)]
            z = float(np.clip(e.z[j] - e.z[i], -1.4, 1.4))
            typical = max(0.18, np.median(np.linalg.norm(e.normals, axis=1)))
            planes[4:, 2] += z / typical
            yield "crossed-wings", planes, [(0, 1, 2, 3), (4, 5, 6, 7)]
            return


def joint_features(graph, surface, edges, e, field, earlier, family):
    areas = np.array([f["areaM2"] for f in graph["roofFaces"]])
    faces = len(areas)
    x = [
        np.log1p(e.roof.area),
        e.roof.area / max(e.roof.convex_hull.area, 1e-9),
        len(e.roof.interiors),
        faces,
        float(areas.min()),
        float(areas.max() / max(areas.sum(), 1e-8)),
        np.mean(areas < 2),
        len(edges),
        len(graph["lines"]),
        len(graph["apexes"]),
        *surface.residuals,
        len(surface.steps) / max(1, len(edges)),
        np.median(np.linalg.norm(surface.planes[:, :2], axis=1)),
    ]
    for kind, j in (("ridge", 0), ("hip", 1), ("valley", 2)):
        lines = np.array([r["points"] for r in graph["lines"] if r["kind"] == kind]).reshape(
            -1, 2, 2
        )
        refs = np.array([r["points"] for r in earlier["lines"] if r["kind"] == kind]).reshape(
            -1, 2, 2
        )
        sizes = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) * e.g
        photos = []
        for p in lines:
            scores = [
                min(a, b) * angle**16 * np.exp(-(gap**2) / 0.65**2)
                for angle, a, b, gap in (joins.rails(p, q, e.g) for q in refs)
            ]
            photos.append(max(scores, default=0))
        loc = lines[:, :1] + np.linspace(0.08, 0.92, 7)[None, :, None] * (
            lines[:, 1:] - lines[:, :1]
        )
        heat = field.at(3 + j, loc.reshape(-1, 2)) if len(lines) else [0]
        physical_edges = [r for r in edges if r["kind"] == kind]
        x.extend(
            [
                len(lines),
                len(refs),
                sizes.sum(),
                sizes.max(initial=0),
                np.mean(photos) if photos else 0,
                np.mean(heat),
                len(physical_edges),
                np.mean([r["evidence"][6 + j] for r in physical_edges]) if physical_edges else 0,
            ]
        )
    peaks = np.array([r["point"] for r in graph["apexes"]]).reshape(-1, 2)
    previous = np.array([r["point"] for r in earlier["apexes"]]).reshape(-1, 2)
    near = np.min(np.linalg.norm(peaks[:, None] - previous, axis=2) * e.g, axis=1, initial=15)
    # Both directions matter: inventing a new summit and losing a supported one
    # are different errors even if the counts are the same.
    cover = np.min(np.linalg.norm(previous[:, None] - peaks, axis=2) * e.g, axis=1, initial=15)
    x.extend(
        [
            len(previous),
            np.mean(near < 0.8) if len(near) else 0,
            np.mean(cover < 0.8) if len(cover) else 0,
            np.mean(field.at(6, peaks)) if len(peaks) else 0,
            np.max(field.at(6, peaks), initial=0) if len(peaks) else 0,
            *[family == k for k in FAMILIES],
        ]
    )
    return np.asarray(x, float)


def measured_faces(original, fitted):
    # Keep the exact footprint vertices, courtyards and IDs used by existing edits.
    attributes = ("slopeDeg", "planeGradient", "heightReferencePixel", "relativeHeightM")
    return [
        {**face, **{k: estimate[k] for k in attributes}}
        for face, estimate in zip(original, fitted, strict=True)
    ]


def supported_layouts(baseline, surface, edges, e, field, earlier):
    """Keep supported native folds and require agreement before completing their graph."""
    old_faces = baseline["roofFaces"]
    old_lines = baseline["lines"]
    old_peaks = np.asarray([a["point"] for a in baseline["apexes"]]).reshape(-1, 2)
    photo_peaks = np.asarray([a["point"] for a in earlier["apexes"]]).reshape(-1, 2)
    evidence = np.concatenate((old_peaks, photo_peaks))
    by_pair = {}
    for line in old_lines:
        by_pair.setdefault(frozenset(line["faces"]), []).append(line)
    preserved, filled = [], []
    added = []
    for k, edge in enumerate(edges):
        points = edge["p"] / e.g + e.origin
        pair = [old_faces[edge[key]]["id"] for key in ("i", "j")]
        native = None
        overlaps = False
        for line in by_pair.get(frozenset(pair), []):
            angle, a, b, dist = joins.rails(points, np.asarray(line["points"]), e.g)
            if angle > 0.98 and dist < 0.15 and min(a, b) > 0.1:
                overlaps = True
                if max(a, b) > 0.95:
                    native = line["kind"]
                    break
        kind = edge["kind"]
        attach = native or "unclassified"
        preserved.append({**edge, "kind": attach})
        if not overlaps and kind in ("ridge", "hip", "valley") and not edge["step"]:
            j = ("ridge", "hip", "valley").index(kind)
            photo = edge["evidence"][6 + j]
            strength = max(edge["convex"], edge["concave"])
            if photo >= 0.64 and strength >= 0.075 and edge["evidence"][9] >= 1.2:
                attach = kind
                added.append(
                    dict(
                        id=f"corroborated-{k}",
                        kind=kind,
                        points=points.round(6).tolist(),
                        faces=pair,
                        score=round(float(photo), 4),
                    )
                )
        filled.append({**edge, "kind": attach})

    for name, branch, extra in (("junctions", preserved, []), ("corroborated", filled, added)):
        if name == "corroborated" and not extra:
            continue
        drawing = physical.drawing(surface, branch, e, field)
        faces = measured_faces(old_faces, drawing["roofFaces"])
        mapping = {
            f["id"]: old["id"] for f, old in zip(drawing["roofFaces"], old_faces, strict=True)
        }
        seams = [
            {**s, "id": "seam-" + s["id"], "faces": [mapping[k] for k in s["faces"]]}
            for s in drawing["visibleSeams"]
        ]
        crests = [
            p for q in old_lines + extra if q["kind"] in ("ridge", "hip") for p in q["points"]
        ]
        crest_nodes = np.asarray(crests).reshape(-1, 2)
        peaks = []
        # An existing peak should be attached to an actual crest. Snap only sub-pixel
        # rounding errors. Larger displacements must pass the independent height check.
        for a in baseline["apexes"]:
            if len(crest_nodes):
                d = np.linalg.norm(crest_nodes - a["point"], axis=1) * e.g
                if d.min() <= 0.12:
                    peaks.append({**a, "point": crest_nodes[d.argmin()].tolist()})
        for a in drawing["apexes"]:
            p = np.asarray(a["point"])
            if not len(crest_nodes) or np.linalg.norm(crest_nodes - p, axis=1).min() * e.g > 0.015:
                continue
            if any(np.linalg.norm(p - b["point"]) * e.g < 0.48 for b in peaks):
                continue
            near = np.linalg.norm(evidence - p, axis=1).min(initial=np.inf) * e.g
            if near <= 0.82 or a["score"] >= 0.48:
                peaks.append({**a, "id": "supported-" + a["id"]})
        yield (
            name,
            dict(
                roofFaces=faces,
                lines=[*old_lines, *extra],
                apexes=peaks,
                visibleSeams=seams,
                faceAudit=dict(openFolds=0, uncertainBoundaries=len(seams), status="candidate"),
            ),
            branch,
        )


def options(im, roof, g, field, baseline, earlier):
    e = plane.evidence(field, roof, g)
    out = []

    def record(name, graph, s, edges):
        x = joint_features(graph, s, edges, e, field, earlier, name)
        out.append((name, graph, x))

    def from_surface(name, faces, beta=None, allow_merge=False):
        if not faces:
            return
        s = physical.fit(faces, e, beta)
        if s is None:
            return
        edges = physical.roles(s, e, field, earlier)
        record(name, physical.drawing(s, edges, e, field), s, edges)
        if allow_merge:
            merged = physical.merge_weak(s, edges)
            if merged:
                from_surface("merge", merged)

    s = physical.fit(physical.metric_faces(baseline, e), e)
    if s is None:
        return [("previous", baseline, np.empty(0))]
    edges = physical.roles(s, e, field, earlier)
    relabelled = physical.drawing(s, edges, e, field)
    record(
        "previous",
        {**baseline, "roofFaces": measured_faces(baseline["roofFaces"], relabelled["roofFaces"])},
        s,
        edges,
    )
    for name, graph, attached in supported_layouts(baseline, s, edges, e, field, earlier):
        record(name, graph, s, attached)
    record("relabel", relabelled, s, edges)
    merged = physical.merge_weak(s, edges)
    if merged:
        from_surface("merge", merged)
    if earlier["lines"]:
        observed = joins.assemble(roof, g, earlier, joins.evidence_lines(earlier, g), None, 2.8)
        from_surface("observed", physical.metric_faces(observed, e))
        if earlier.get("roofFaces"):
            restored = joins.assemble(
                roof, g, earlier, joins.evidence_lines(earlier, g), earlier, 2.1
            )
            from_surface("restored", physical.metric_faces(restored, e))
    for name, raw, wings in [*plane.template_planes(e), *guide_wings(e, earlier)]:
        beta = plane.fit_template(e, raw, wings, name)
        parts = plane.geometry.partition(e.roof, beta, wings)
        if parts:
            group = (
                "gable"
                if name.startswith("gable-")
                else "wings"
                if name.startswith("joined-")
                else name
            )
            from_surface(group, [p for _, p in parts], np.asarray([beta[i] for i, _ in parts]))
    return out


def features(opts):
    x = np.asarray([q[2] for q in opts], np.float32)
    return np.column_stack((x, x - x[0], x - x.mean(0))).astype(np.float32)


def identity():
    return dict(
        engine=DIGEST(__file__),
        surface=DIGEST(physical.__file__),
        parent=DIGEST(parent.CARD),
        geometry=DIGEST(plane.geometry.__file__),
        field=DIGEST(plane.field_model.WEIGHTS),
        weights=DIGEST(WEIGHTS),
    )


@lru_cache(maxsize=2)
def _load(raw, hashes):
    card = json.loads(raw)
    if card["version"] != VERSION or dict(hashes) != card["sha256"]:
        raise ValueError("Changed joint roof model")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        weights = [
            {key.split("_", 1)[1]: f[key] for key in f if key.startswith(k + "_")} for k in TASKS
        ]
    return card, weights


def registered():
    parent.registered()
    return _load(CARD.read_bytes(), tuple(identity().items()))


def scores(opts, weights):
    x = features(opts)
    return np.stack([plane.rank.tree_scores(x, w) for w in weights], axis=1)


def choose(pred, policy):
    delta = pred - pred[0]
    total = delta @ policy["weights"]
    total[1:] -= policy["margin"]
    if "maxTaskLoss" in policy:
        total[delta.min(axis=1) < -policy["maxTaskLoss"]] = -np.inf
    return int(total.argmax())


def output(opts, index):
    name, graph, _ = opts[index]
    return {
        **graph,
        "version": VERSION,
        "source": "aerial",
        "layout": name,
        "status": "joint roof geometry trial",
        "checkpointSha256": DIGEST(CARD),
        "jointLayout": name,
        "faceAudit": graph.get(
            "faceAudit",
            {
                "openFolds": 0,
                "uncertainBoundaries": len(graph.get("visibleSeams", [])),
                "status": "candidate",
            },
        ),
    }


def complete(im, roof, g, field, baseline, earlier):
    card, weights = registered()
    opts = options(im, roof, g, field, baseline, earlier)
    index = choose(scores(opts, weights), card["policy"]) if len(opts) > 1 else 0
    return output(opts, index)


def predict(photo, roof, g):
    field = plane.field_model.infer(photo, roof, g)
    earlier = joins.aerial.predict(photo, roof, g)
    planes = plane.predict(photo, roof, g, field=field)
    base = parent.parent.parent.classify(
        joins.choose(photo, roof, g, earlier, planes, field), roof, g, field
    )
    baseline = parent_drawing(photo, roof, g, field, earlier, base)
    return complete(photo, roof, g, field, baseline, earlier)
