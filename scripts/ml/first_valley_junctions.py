"""Find a first drainage crease from an eave using the RGB photograph and roof outline."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from . import intersecting_pitch_evidence as image_geometry
from . import intersecting_pitch_valleys as folds
from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import cross, units
from .roof_terrace_evidence import RoofImage

VERSION = "first-valley-junction-v1"
KINDS = ("eave to junction", "across eaves", "parallel roof bay", "between photographed crests")
POLICIES = ("junction", "fullWidth", "bays", "midspan")
MODEL = Path(__file__).parent / "data/fold-model" / VERSION
EMPTY = np.empty((0, 2, 2))


def nearest_rim(points, rim):
    edge = rim[:, 1] - rim[:, 0]
    delta = points[:, None] - rim[None, :, 0]
    t = ((delta * edge).sum(2) / np.maximum((edge * edge).sum(1), 1e-9)).clip(0, 1)
    feet = rim[None, :, 0] + t[:, :, None] * edge
    gap = np.linalg.norm(feet - points[:, None], axis=2)
    idx = gap.argmin(1)
    return feet[np.arange(len(idx)), idx], gap[np.arange(len(idx)), idx]


def rim_spans(edges, rim, nodes):
    """Continue visible straight seams to the first boundary on each side of the roof."""
    if not len(edges):
        return EMPTY
    mid = edges.mean(1)
    axis = units(edges[:, 1] - edges[:, 0])
    size = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    edge = rim[:, 1] - rim[:, 0]
    den = cross(axis[:, None], edge)
    stable = abs(den) > 0.12 * np.linalg.norm(edge, axis=1)
    safe = np.where(stable, den, 1.0)
    d = rim[None, :, 0] - mid[:, None]
    t = cross(d, edge) / safe
    across = cross(d, axis[:, None]) / safe
    ok = stable & (across >= -1e-8) & (across <= 1 + 1e-8)
    lo = np.max(np.where(ok & (t < 0), t, -np.inf), axis=1)
    hi = np.min(np.where(ok & (t > 0), t, np.inf), axis=1)
    valid = np.isfinite(lo) & np.isfinite(hi)
    mid, axis, size, lo, hi, edges = [a[valid] for a in (mid, axis, size, lo, hi, edges)]
    ends = mid[:, None] + np.column_stack([lo, hi])[:, :, None] * axis[:, None]
    full = size >= np.maximum(1.6, (hi - lo) * 0.22)
    packs = [ends[full]]
    for side, far in ((0, 1), (1, 0)):
        gap = np.linalg.norm(ends[:, side] - edges[:, side], axis=1)
        use = gap <= np.maximum(1.4, size * 0.75)
        packs.append(np.stack([ends[use, side], edges[use, far]], axis=1))
        if len(nodes):
            diff = nodes[None] - mid[:, None]
            along = (diff * axis[:, None]).sum(2)
            lateral = abs(cross(diff, axis[:, None]))
            inside = (along > lo[:, None] + 0.3) & (along < hi[:, None] - 0.3)
            near = (lateral < 0.44) & (abs(along) < size[:, None] * 0.82 + 1.8) & inside
            ix, j = np.where(near & use[:, None])
            packs.append(np.stack([ends[ix, side], nodes[j]], axis=1))
    return np.concatenate(packs)


def geometry(view, roof, g):
    shape = orient(scale(roof, xfact=g, yfact=g, origin=(0, 0)), sign=1)
    rim = np.concatenate(
        [
            np.stack([r.coords[:-1], r.coords[1:]], axis=1)
            for r in (shape.exterior, *shape.interiors)
        ]
    )
    corners = image_geometry.corners(shape)
    edges = wings.image_edges(view, g)
    _, nodes = image_geometry.observed(view, g)
    joins = image_geometry.proposals(shape, corners, [(edges, nodes)], [])
    # Middle-of-side outlets include repeated roof bays and meet the opposite eave.
    paths = np.concatenate([joins, rim_spans(edges, rim, nodes)])
    if not len(paths):
        return shape, rim, edges, nodes, EMPTY
    feet, gap = nearest_rim(paths.reshape(-1, 2), rim)
    gap = gap.reshape(-1, 2)
    paths = np.where((gap <= 0.32)[:, :, None], feet.reshape(-1, 2, 2), paths)
    paths = paths[gap.min(1) <= 0.32]
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    paths = paths[(length >= 1.35) & (length <= 58)]
    paths = paths[wings.unique(paths, 0.15)]
    paths = paths[covers(shape.buffer(0.001), linestrings(paths))]
    return shape, rim, edges, nodes, paths


def outside_shade(view, rim, g):
    sizes = np.linalg.norm(rim[:, 1] - rim[:, 0], axis=1)
    keep = sizes >= 1.0
    if not keep.any():
        return np.zeros(2)
    seg = rim[keep]
    # Polygon exteriors are counterclockwise in the image coordinate plane.
    # Compare the dark band immediately outside several eaves to the ground farther out.
    rgb = view.sample(
        view.gray, (seg / g - view.origin) * view.scale, [-3.0, -1.25, -0.55, 0.65], 13
    )
    ground = rgb[:, :, 0]
    band = rgb[:, :, 1:3].mean(2)
    dark = np.clip((ground - band) * 0.7 + (rgb[:, :, 3] - band) * 0.3, -45, 45).mean(1)
    inward = units(seg[:, 1] - seg[:, 0])[:, ::-1] * [-1, 1]
    vec = np.average(inward * dark[:, None], axis=0, weights=np.minimum(sizes[keep], 20))
    return vec


def features(view, g, shape, rim, edges, nodes, paths):
    if not len(paths):
        return np.empty((0, 0), dtype="f4"), np.empty(0, bool)
    vec = paths[:, 1] - paths[:, 0]
    # Give a run a stable orientation independent of endpoint ordering by the segment detector.
    flip = (vec[:, 0] < 0) | ((abs(vec[:, 0]) < 1e-7) & (vec[:, 1] < 0))
    paths = np.where(flip[:, None, None], paths[:, ::-1], paths)
    u = units(paths[:, 1] - paths[:, 0])
    n = u[:, ::-1] * [-1, 1]
    length = np.linalg.norm(vec, axis=1)
    _, gap = nearest_rim(paths.reshape(-1, 2), rim)
    gap = gap.reshape(-1, 2)
    through = gap.max(1) < 0.08
    points, axes, reflex, widths = image_geometry.corners(shape)
    cols = [
        length,
        gap.max(1),
        gap.min(1),
        through.astype(float),
        abs(np.sin(2 * (np.arctan2(u[:, 1], u[:, 0]) - view.axis))),
    ]
    for group in (points[reflex], points[~reflex], nodes):
        distance = (
            np.linalg.norm(paths[:, :, None] - group, axis=3).min(2)
            if len(group)
            else np.full(gap.shape, 25.0)
        )
        cols.extend([distance.min(1).clip(0, 20), distance.max(1).clip(0, 20)])
    if reflex.any():
        pts, ax = points[reflex], axes[reflex]
        differences = paths[:, :, None] - pts
        distances = np.linalg.norm(differences, axis=3)
        weights = np.exp(-distances * 2)
        agreement = np.stack([u @ ax.T, (-u) @ ax.T], axis=1)
        cols.append((weights * agreement.clip(0, 1)).max((1, 2)))
    else:
        cols.append(np.zeros(len(paths)))
    local = (paths / g - view.origin) * view.scale
    sample = view.sample(
        view.rgb, local, [-3.1, -1.55, -0.70, -0.32, -0.12, 0, 0.12, 0.32, 0.70, 1.55, 3.1], 17
    )
    grey = sample @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sun = outside_shade(view, rim, g)
    sun_component = n @ sun
    for i in range(5):
        a, b = grey[:, :, i], grey[:, :, -1 - i]
        delta = b - a
        tone = delta.mean(1)
        trough = np.minimum(a, b) - grey[:, :, 5]
        cols.extend(
            (
                tone,
                abs(tone),
                np.std(delta, 1),
                np.median(trough, 1),
                np.mean(trough > 3, axis=1),
                tone * sun_component / 20,
                tone * n[:, 0],
                tone * n[:, 1],
            )
        )
        colour = (sample[:, :, -1 - i] - sample[:, :, i]).mean(1)
        cols.extend(
            [
                colour[:, 0] - colour[:, 2],
                np.linalg.norm(colour - colour.mean(1, keepdims=True), axis=1),
            ]
        )
    cols.extend(
        [grey[:, :, 5].mean(1), grey[:, :, 5].std(1), np.linalg.norm(sun) * np.ones(len(paths))]
    )
    strip = view.sample(view.distance, local, [0], 11)[:, :, 0]
    cols.extend((strip[:, 5], strip.mean(1), length / (strip.max(1) + 0.15)))
    # A projected line backed by several collinear fragments can survive a skylight or a tree.
    # Parallel roof bays supply spacing and relative shading evidence on both sides.
    if len(edges):
        e = units(edges[:, 1] - edges[:, 0])
        delta = edges[None] - paths[:, None, :1]
        along = (delta * u[:, None, None]).sum(3)
        side = cross(u[:, None, None], delta)
        side_mean = side.mean(2)
        overlap = (np.minimum(length[:, None], along.max(2)) - np.maximum(0, along.min(2))).clip(
            0
        ) / length[:, None]
        angle = abs(u @ e.T)
        score = np.exp(-2.5 * abs(side).mean(2) - 18 * (1 - angle)) * overlap
        cols.extend((score.max(1), score.sum(1).clip(0, 4)))
        parallel = (angle > 0.98) & (overlap > 0.28) & (np.ptp(side, axis=2) < 0.75)
        for sign in (-1, 1):
            off = side_mean * sign
            near = parallel & (off > 0.85) & (off < 14)
            nearest = np.min(np.where(near, off, 16.0), axis=1)
            # Multiple LSD responses on the same colour edge must count as one neighbouring seam.
            bands = np.stack(
                [(near & (off >= k) & (off < k + 1)).any(1) for k in range(1, 14)], axis=1
            )
            cols.extend((nearest, bands.sum(1)))
    else:
        cols.extend([np.zeros(len(paths))] * 6)
    # Contrast at each termination and whether the transition continues into another surface.
    for offset in (0, 1):
        pos = np.where((gap[:, 0] <= gap[:, 1]) == bool(offset == 0), 0, 1)
        idx = np.arange(len(pos))
        tip = paths[idx, pos]
        direct = np.where((pos == 0)[:, None], u, -u)
        probe = np.stack([tip - 1.7 * direct, tip - 0.12 * direct], axis=1)
        flank = view.sample(view.gray, (probe / g - view.origin) * view.scale, [-0.62, 0, 0.62], 9)
        cols.extend(
            (
                flank.mean((1, 2)),
                np.abs(flank[:, :, 0] - flank[:, :, 2]).mean(1),
                (np.minimum(flank[:, :, 0], flank[:, :, 2]) - flank[:, :, 1]).mean(1),
            )
        )
    cols.extend(
        [
            np.full(len(paths), v)
            for v in (
                shape.area,
                shape.length**2 / shape.area,
                reflex.sum(),
                len(edges),
                *view.relief_features(),
            )
        ]
    )
    return np.column_stack(cols).astype("f4"), through


def observe(photo, roof, g):
    view = RoofImage(photo, roof, g)
    shape, rim, edges, nodes, paths = geometry(view, roof, g)
    x, through = features(view, g, shape, rim, edges, nodes, paths)
    return paths, x, through


def eligible(graph, roof, g):
    if not roof.is_valid or not 0.025 <= g <= 0.45 or not 15 <= roof.area * g * g <= 3900:
        return False
    family = graph.get("roofForm", {}).get("family")
    return (
        family in ("pitched", "mixed", "unresolved")
        and graph.get("source") in (None, "aerial")
        and not any(
            graph.get(k)
            for k in (
                "firstValleyJunction",
                "heightSource",
                "roof_line_edits",
                "geometry_reviewed",
                "singlePlaneModel",
                "singlePlaneReview",
                "roofAttachments",
            )
        )
        and not graph.get("terraceModel", {}).get("heightSource")
        and not any(
            q["kind"] == "valley"
            or q.get("heightSource")
            or q.get("source") in ("human", "reviewer")
            for q in graph["lines"]
        )
    )


def active(roof, graph):
    mark = graph.get("eaveKeypoints", {})
    return Polygon(mark["ring"], mark.get("holes", [])) if mark.get("applied") else roof


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    files = [
        (MODEL.with_suffix(".npz"), "weights"),
        (MODEL.with_name(MODEL.name + "-bays.npz"), "bayWeights"),
        (MODEL.with_name(MODEL.name + "-groups.npz"), "groupWeights"),
        (MODEL.with_name(MODEL.name + "-roles.npz"), "roleWeights"),
        (MODEL.with_name(MODEL.name + "-midspan.npz"), "midspanWeights"),
        (MODEL.with_name(MODEL.name + "-presence.npz"), "presenceWeights"),
        (MODEL.with_name(MODEL.name + "-crests.npz"), "crestWeights"),
    ]
    heads = []
    for file, key in files:
        if card["version"] != VERSION or hashlib.sha256(file.read_bytes()).hexdigest() != card[key]:
            raise ValueError("First-valley model registration differs")
        with np.load(file, allow_pickle=False) as saved:
            heads.append(dict(saved))
    return card, *heads


def scores(x, head):
    from .roof_shape_model import estimates

    if not len(x):
        return np.empty(0)
    hit, endpoint = estimates(x, head).T
    return 0.7 * hit + 0.3 * endpoint


def observations(photo, roof, g):
    from . import parallel_roof_bays, valleys_between_crests

    paths, x, through = observe(photo, roof, g)
    bay, features = parallel_roof_bays.observe(photo, roof, g)
    mids, mx = valleys_between_crests.observe(photo, roof, g, bay, features)
    return dict(p=paths, x=x, through=through, bay=bay, bf=features, mids=mids, mx=mx)


def ranked(bank, head, bay_head, group_head, role_head, midspan_head, presence_head):
    from .parallel_roof_bays import bank_features
    from .roof_shape_model import estimates

    p = bank["p"]
    x = bank["x"]
    through = bank["through"].astype(int)
    vector = roof_evidence(x, bank["bf"])
    has_valley, has_bay = (
        estimates([vector], presence_head)[0] if vector is not None else (0.0, 0.0)
    )
    first = scores(x, head)
    conditional = scores(x, role_head)
    confidence = first * (0.35 + 0.65 * has_valley) * (0.85 + 0.15 * conditional)
    # Conditional role is useful on a long real seam. Texture-only candidates
    # on the same roof should not receive the likelihood of a known fold.
    full = through == 1
    confidence[full] = np.sqrt(first[full] * conditional[full]) * (0.2 + 0.8 * has_bay)
    mids = bank["mids"]
    if len(mids):
        midscore = scores(bank["mx"], midspan_head) * (0.25 + 0.75 * has_bay)
        p = np.concatenate([p, mids])
        confidence = np.r_[confidence, midscore]
        through = np.r_[through, np.full(len(mids), 3)]
    bay = bank["bay"]
    if not len(bay):
        return p, confidence, through
    bf = bank["bf"]
    raw = scores(bf[:, :-1], bay_head)
    # Select a single position across the shadow/colour transition of each physical seam.
    peaks = np.array(
        [
            ix[np.argmax(raw[ix])]
            for tag in np.unique(bf[:, -1])
            for ix in [np.flatnonzero(bf[:, -1] == tag)]
        ]
    )
    bank_score = np.zeros(len(bf))
    groups = list(bank_features(bf))
    if groups:
        kinds, role = estimates([f for _, f in groups], group_head).T
        for (mask, _), prob, valley in zip(groups, kinds, role, strict=True):
            bank_score[mask] = 0.5 * prob + 0.5 * valley
    bf, raw, bay = bf[peaks], raw[peaks], bay[peaks]
    direction = (bf[:, 2:4] @ bf[:, 2:4].T) > 0.996
    same = direction & (np.sign(bf[:, 10, None]) == np.sign(bf[None, :, 10]))
    pooled = np.array([np.median(raw[row]) for row in same])
    return (
        np.concatenate([p, bay]),
        np.r_[
            confidence,
            np.sqrt((0.7 * raw + 0.3 * pooled) * bank_score[peaks]) * (0.25 + 0.75 * has_bay),
        ],
        np.r_[through, np.full(len(bay), 2)],
    )


def insert(graph, path, roof, g, score):
    result = folds.insert(graph, path, roof, g, score, graph["roofForm"]["family"])
    if result is None and graph.get("roofFaces"):
        result = wings.open_face(graph, path, roof, g, score)
    if result is None:
        return None
    lines = result["lines"]
    return {
        **result,
        "lines": [*lines[:-1], {**lines[-1], "source": "first valley from the aerial"}],
    }


def apply(graph, roof, g, paths, confidence, through, policy):
    result = graph
    added = []
    reviews = []
    bay_drawn = False
    cut = np.choose(
        np.asarray(through, dtype=int),
        [policy.get(k, 1.01) for k in POLICIES],
    )
    order = np.argsort(-confidence, kind="stable")
    for i in order:
        score = float(confidence[i])
        kind = KINDS[int(through[i])]
        if score < cut[i]:
            if len(reviews) < 2 and score >= policy.get("review", 0.35):
                # Show distinct alternatives even when multiple offsets follow one gutter.
                others = [np.asarray(v["points"]) * g for v in reviews]
                if not folds.same_branch(paths[i], others).any():
                    reviews.append(
                        dict(
                            points=(paths[i] / g).round(6).tolist(),
                            score=round(score, 5),
                            kind=kind,
                        )
                    )
            continue
        if through[i] >= 2 and bay_drawn:
            continue
        updated = insert(result, paths[i] / g, roof, g, score)
        if updated is None:
            continue
        bay_drawn |= through[i] >= 2
        line = updated["lines"][-1]
        added.append(dict(id=line["id"], kind=kind, score=round(score, 5), points=line["points"]))
        result = updated
        if len(added) >= policy["limit"]:
            break
    return {
        **result,
        "firstValleyJunction": dict(
            version=VERSION, candidates=len(paths), added=added, review=reviews
        ),
    }


def draw_ranked(graph, roof, g, paths, confidence, through, policy):
    drawing = apply(graph, roof, g, paths, confidence, through, policy)
    decision = drawing["firstValleyJunction"]
    if decision["added"] or not len(paths):
        return drawing
    # A review request can ask for one physically possible crease even on a roof where
    # the automatic model abstains. Prefer the repeated direction when three full bays agree.
    bay = np.flatnonzero(through == 2)
    repeated = []
    if len(bay) >= 3:
        pts = paths[bay]
        axes = units(pts[:, 1] - pts[:, 0])
        mids = pts.mean(1)
        for i, axis in enumerate(axes):
            parallel = abs(axes @ axis) > 0.992
            offsets = np.sort((mids[parallel] - mids[i]) @ (axis[::-1] * [-1, 1]))
            spacing = np.diff(offsets)
            gaps = spacing[(spacing >= 1.45) & (spacing <= 17)]
            if len(gaps) >= 2 and np.min(abs(gaps / np.median(gaps) - 1)) < 0.26:
                repeated.append(bay[i])
    # Both lists are chosen solely from camera evidence. A rejected path cannot bypass
    # the same containment, duplicate and face-insertion checks as an automatic line.
    order = (
        list(np.asarray(repeated, dtype=int)[np.argsort(-confidence[repeated], kind="stable")])
        if repeated
        else []
    )
    if repeated:
        inside = np.flatnonzero(through == 3)
        inside = inside[np.argsort(-confidence[inside], kind="stable")]
        order = [*inside, *order]
    order.extend(np.argsort(-confidence, kind="stable"))
    for i in dict.fromkeys(order):
        if confidence[i] <= 0:
            continue
        new = insert(graph, paths[i] / g, roof, g, float(confidence[i]))
        if new is not None:
            line = new["lines"][-1]
            decision["nomination"] = dict(
                id=line["id"],
                kind=KINDS[int(through[i])],
                points=line["points"],
                score=round(float(confidence[i]), 5),
            )
            break
    return drawing


def drawing(graph, roof, g, bank, card, heads):
    from . import adjacent_crest_valleys

    paths, confidence, through = ranked(bank, *heads[:-1])
    base = draw_ranked(graph, roof, g, paths, confidence, through, card["policy"])
    return adjacent_crest_valleys.apply(graph, base, roof, g, bank, heads[-1], card["crestPair"])


def revise(graph, photo, roof, g):
    if not eligible(graph, roof, g):
        return graph
    roof = active(roof, graph)
    card, *heads = registered()
    return drawing(graph, roof, g, observations(photo, roof, g), card, heads)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    from . import roof_form_router

    enabled = include_wing_spans == "first-valleys"
    parent = roof_form_router.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="paired-valleys" if enabled else include_wing_spans,
        **options,
    )
    return revise(parent, photo, roof, g) if enabled else parent


def roof_evidence(x, bay):
    """Summarise outline complexity, relief, and the distribution of visible creases."""
    if not len(x):
        return None
    # Whole-roof variables are repeated for each candidate. The distribution describes
    # whether reflex corners and lateral colour changes recur on multiple visible lines.
    columns = [0, 1, 4, 5, 6, 7, 9, 11, 13, 17, 23, 33, 43, 53, 63, 67, 69, 70, 71, 72, 73, 74]
    stats = np.quantile(x[:, columns], [0.25, 0.5, 0.8, 0.95, 1], axis=0).ravel()
    return np.r_[len(x), len(bay), x[0, 80:], stats]
