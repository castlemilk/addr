"""Compare an existing valley with source-supported alternatives and continuous extensions."""

import json
from functools import lru_cache

import numpy as np
from shapely import distance, points
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon

from . import roof_line_continuity as continuity
from . import roof_wing_axes as wings
from . import valley_endpoint_guard as earlier
from . import valley_endpoint_routes as routes
from .direct_valley_inference import sample
from .valley_branches import probabilities, tree_scores

policy = earlier.policy
field = policy.field
VERSION = "full-valley-lines-v35"
CARD = earlier.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")
FAMILIES = ("extend", "replace", "add", "snap")
SCORE_MODES = ("pair", "supported", "combined", "measured", "measuredAndImage", "joined")


def directions(p):
    v = p[:, 1] - p[:, 0]
    length = np.linalg.norm(v, axis=1)
    u = v / np.maximum(length[:, None], 1e-8)
    return length, u, u[:, ::-1] * [-1, 1]


def line_key(p):
    return tuple(sorted(map(tuple, np.round(p, 5))))


def crossing(tip, direction, lines):
    """Forward intersections with other non-collinear folds, constrained to their segments."""
    delta = lines[:, 1] - lines[:, 0]
    denom = field.cross(direction, delta)
    usable = abs(denom) > 0.20 * np.maximum(0.01, np.linalg.norm(delta, axis=1))
    scale_ = np.where(usable, denom, 1)
    off = lines[:, 0] - tip
    along = field.cross(off, delta) / scale_
    position = field.cross(off, direction) / scale_
    return along[usable & (along >= -0.02) & (position >= -1e-6) & (position <= 1 + 1e-6)]


class Surface:
    def __init__(self, image, roof, g, graph):
        self.image, self.outline, self.g = image, roof, g
        self.roof = scale(roof, xfact=g, yfact=g, origin=(0, 0))
        if not self.roof.is_valid:
            # Coincident courtyard edges can cross by a floating-point unit
            # under scaling. Keep only the valid area used to constrain a line.
            repaired = self.roof.buffer(0)
            if repaired.is_empty or abs(repaired.area - self.roof.area) > max(
                1e-7, 1e-9 * self.roof.area
            ):
                raise ValueError("Changing to ground metres altered the roof area")
            self.roof = repaired
        self.graph = graph
        self.lines = {q["id"]: np.asarray(q["points"]) * g for q in graph["lines"]}
        detector = routes.Routes(image, roof, g)
        self.native, self.axes = detector.native, detector.dirs
        self.anchors = detector.bank.anchors
        self.ridges = np.asarray(
            [self.lines[q["id"]] for q in graph["lines"] if q["kind"] in ("ridge", "hip")]
        ).reshape(-1, 2, 2)
        self.old_scores = {q["id"]: float(q.get("score", 0.5)) for q in graph["lines"]}
        self.photo = None
        self.aerial = None

    def evidence_for(self, p):
        """Features from the native colour, independently inferred plane slopes and both tips."""
        if self.photo is None:
            self.photo = wings.Photo(self.image, self.outline, self.g)
        photo, g = self.photo, self.g
        length, u, normal = directions(p)
        q = p[:, :1] + (p[:, 1:] - p[:, :1]) * np.linspace(0.07, 0.93, 13)[None, :, None]
        sides = normal[:, None]
        z = photo.field.at(2, q / g)
        cols = [length, *photo.profiles(p).T]
        for k in (3, 4, 5):
            val = photo.field.at(k, q / g)
            cols.extend((val.mean(1), np.quantile(val, 0.2, axis=1)))
        for width in (0.6, 1.2):
            left, right = (q + sides * width) / g, (q - sides * width) / g
            rise = np.minimum(photo.field.at(2, left), photo.field.at(2, right)) - z
            a = photo.field.at(0, left) * sides[:, :, 0] + photo.field.at(1, left) * sides[:, :, 1]
            b = (
                -photo.field.at(0, right) * sides[:, :, 0]
                - photo.field.at(1, right) * sides[:, :, 1]
            )
            cols.extend((rise.mean(1), np.quantile(rise, 0.2, axis=1), np.minimum(a, b).mean(1)))
        tips = []
        for side, sign in ((0, -1), (1, 1)):
            tip = p[:, side]
            ray = sign * u
            across = tip[:, None] + ray[:, None] * np.array([-0.85, -0.4, 0.35, 0.8])[None, :, None]
            a, b = (
                sample(photo.gray, (across + s * 0.35 * sides) / g - photo.origin) for s in (1, -1)
            )
            contrast = abs(a - b) / 255
            val = photo.field.at(5, across / g)
            ends = self.native.reshape(-1, 2)
            near = (
                np.linalg.norm(ends[None] - tip[:, None], axis=2).min(1)
                if len(ends)
                else np.full(len(p), 15.0)
            )
            tips.append(
                np.column_stack(
                    (
                        distance(self.roof.boundary, points(tip)),
                        near.clip(0, 15),
                        val[:, :2].mean(1) - val[:, 2:].mean(1),
                        contrast[:, :2].mean(1) - contrast[:, 2:].mean(1),
                    )
                )
            )
        # A valley commonly connects a returning eave to another fold. Measure
        # direction at the eave and the number of distinct creases meeting the other end.
        anchor_data = np.tile([18.0, 0.0, 18.0, 0.0], (len(p), 1))
        if self.anchors:
            starts = np.asarray([a.start for a in self.anchors])
            rays = np.asarray([a.direction for a in self.anchors])
            ds = np.linalg.norm(p[:, :, None] - starts, axis=-1)
            align = np.stack([u @ rays.T, -u @ rays.T], axis=1)
            merit = ds + 1.5 * (1 - align)
            side, which = np.unravel_index(merit.reshape(len(p), -1).argmin(1), merit.shape[1:])
            ix = np.arange(len(p))
            widths = np.array([q.widths for q in self.anchors])[which]
            sides_eave = np.array([q.sides for q in self.anchors])[which]
            ratios = (
                2
                * length[:, None]
                * abs(field.cross(u[:, None], sides_eave))
                / np.maximum(widths, 0.1)
            )
            anchor_data = np.column_stack(
                [
                    ds[ix, side, which].clip(0, 18),
                    align[ix, side, which],
                    np.min(abs(ratios - 1), axis=1),
                    ds.min(axis=(1, 2)) < 0.45,
                ]
            )
        junction = []
        for location in p.transpose(1, 0, 2):
            if len(self.ridges):
                d = location[:, None, None] - self.ridges
                tips_d = np.linalg.norm(d, axis=-1).min(2)
                v = self.ridges[:, 1] - self.ridges[:, 0]
                coeff = np.clip((d[:, :, 0] * v).sum(2) / (v * v).sum(1).clip(0.001), 0, 1)
                off = np.linalg.norm(d[:, :, 0] - coeff[:, :, None] * v, axis=2)
                junction.append(
                    np.column_stack([tips_d.min(1), off.min(1), (tips_d < 0.60).sum(1)])
                )
            else:
                junction.append(np.tile([20, 20, 0], (len(p), 1)))
        return np.column_stack(
            [
                *cols,
                np.minimum(*tips),
                np.maximum(*tips),
                anchor_data,
                np.minimum(*junction),
                np.maximum(*junction),
            ]
        )

    def features(self, offers):
        if not offers:
            return np.empty((0, 0), np.float32)
        # Shared source lines can have many alternative stops. Measure each distinct line once.
        unique = {}
        for q in offers:
            for p in (q["points"], q.get("previous", q["points"])):
                unique.setdefault(line_key(p), len(unique))
        values = self.evidence_for(np.array(list(unique)) * self.g)
        ids = [unique[line_key(q["points"])] for q in offers]
        older = [unique[line_key(q.get("previous", q["points"]))] for q in offers]
        new = np.array([q["points"] for q in offers]) * self.g
        old = np.array([q.get("previous", q["points"]) for q in offers]) * self.g
        ol, v, n = directions(old)
        nl, u, _ = directions(new)
        t = (new - old[:, :1]) @ v[:, :, None]
        lo, hi = np.sort(t[:, :, 0], axis=1).T
        lateral = np.sort(abs(((new - old[:, :1]) * n[:, None]).sum(2)), axis=1)
        retained = (np.minimum(ol, hi) - np.maximum(0, lo)).clip(0) / np.maximum(ol, 0.1)
        extended = np.sort(np.column_stack([-lo, hi - ol]), axis=1)
        movement = np.minimum(
            np.linalg.norm(old - new, axis=2).max(1),
            np.linalg.norm(old - new[:, ::-1], axis=2).max(1),
        )
        a, b = values[older], values[ids]
        # A weak extension must not borrow the optical evidence of the sound
        # portion it shares with the existing line.
        flip = np.linalg.norm(old - new, axis=2).sum(1) > np.linalg.norm(
            old - new[:, ::-1], axis=2
        ).sum(1)
        aligned = np.where(flip[:, None, None], new[:, ::-1], new)
        moved = np.linalg.norm(old - aligned, axis=2).argmax(1)
        ix = np.arange(len(new))
        tail = np.stack([old[ix, moved], aligned[ix, moved]], axis=1)
        tail = np.where((movement > 0.10)[:, None, None], tail, aligned)
        extra = self.evidence_for(tail)
        return np.column_stack(
            [
                *[np.array([q["family"] == k for q in offers]) for k in FAMILIES],
                nl / np.maximum(ol, 0.1),
                nl - ol,
                abs((u * v).sum(1)),
                lateral,
                retained,
                extended,
                movement,
                [q.get("confidence", 0.5) for q in offers],
                [self.old_scores.get(q.get("old"), 0.5) for q in offers],
                extra,
                b,
                a,
                b - a,
            ]
        ).astype(np.float32)

    def stops(self, tip, ray, max_dist, others):
        if max_dist < 0.32 or self.roof.boundary.distance(Point(tip)) <= 0.15:
            return []
        intersections = crossing(tip, ray, others)
        stop = min(float(intersections.min(initial=max_dist)), max_dist)
        if stop < 0.32:
            return []
        events = [stop]
        if len(self.native):
            extent = (self.native - tip) @ ray
            gap = abs(field.cross(self.native.mean(axis=1) - tip, ray))
            aligned = (abs(self.axes @ ray) > np.cos(np.deg2rad(12))) & (gap < 0.42)
            contiguous = (extent.min(1) <= 0.85) & (extent.max(1) >= 0.32)
            events.extend(extent[aligned & contiguous].max(1))
        # An endpoint of another crease can meet this crease inside a roof plane.
        ends = others.reshape(-1, 2) - tip
        events.extend((ends @ ray)[abs(field.cross(ends, ray)) < 0.26])
        result = []
        for d in sorted((float(d) for d in events if 0.32 <= d <= stop + 1e-6), reverse=True):
            if all(abs(d - old) > 0.20 for old in result):
                result.append(d)
        return result[:5]

    def extensions(self, seed, old_id):
        p = np.asarray(seed) * self.g
        v, length = continuity.unit(p)
        if length < 1.1:
            return []
        span = wings.span(self.roof, p.mean(0), v)
        if span is None or not self.roof.buffer(0.035).covers(LineString(p)):
            return []
        others = np.array([s for k, s in self.lines.items() if k != old_id]).reshape(-1, 2, 2)
        pos = (span - p[0]) @ v
        # A cap limits the search distance. It cannot supply a made-up stop.
        reach = min(12.0, max(2.6, length * 1.6))
        travel = [
            self.stops(p[i], sign * v, d, others)
            for i, sign, d in ((0, -1, -pos.min()), (1, 1, pos.max() - length))
        ]
        a, b = ([0.0, *[x for x in group if x <= reach]] for group in travel)
        return [
            dict(
                old=old_id,
                family="extend",
                previous=np.asarray(seed).tolist(),
                points=(np.stack([p[0] - left * v, p[1] + right * v]) / self.g).tolist(),
            )
            for left in a
            for right in b
            if left or right
        ]

    def conflicts(self, q, rows):
        other = [r for r in rows if r["id"] != q.get("old") and r["kind"] == "valley"]
        for r in other:
            band = earlier.shared_band(q["points"], r["points"], self.g)
            if band is None:
                continue
            if self.aerial is None:
                self.aerial = continuity.Aerial(self.image, self.outline, self.g)
            if not continuity.separated(self.aerial, band, rows, "valley"):
                return True
        return False

    def snap_ends(self, seed, old_id):
        """Connect near misses to a physically distinct junction even when the ray passes beside it."""
        p = np.asarray(seed) * self.g
        direction, length = continuity.unit(p)
        if length < 1.1:
            return []
        targets = [a.start for a in self.anchors] + list(self.ridges.reshape(-1, 2))
        if not targets:
            return []
        targets = np.unique(np.round(targets, 6), axis=0)
        other = np.array([s for k, s in self.lines.items() if k != old_id]).reshape(-1, 2, 2)
        choices = []
        for index, ray in ((0, -direction), (1, direction)):
            offset = targets - p[index]
            gap = np.linalg.norm(offset, axis=1)
            along, side = offset @ ray, abs(field.cross(offset, ray))
            # An end already at a model junction should stay there. A near miss
            # may move sideways by up to two source pixels to meet that junction.
            options = [p[index]]
            if gap.min() > 0.12:
                ok = (
                    (gap <= min(3.2, 0.45 * length))
                    & (along >= -0.65)
                    & (side <= max(0.45, 2 * self.g))
                )
                for j in sorted(np.flatnonzero(ok), key=lambda j: gap[j] + 2 * side[j])[:3]:
                    step = offset[j] / gap[j]
                    intercept = crossing(p[index], step, other).min(initial=gap[j])
                    if intercept >= gap[j] - 0.12:
                        options.append(targets[j])
            choices.append(options)
        out = []
        for a in choices[0]:
            for b in choices[1]:
                z = np.stack([a, b])
                axis, new_length = continuity.unit(z)
                if (
                    np.array_equal(z, p)
                    or new_length < 1.1
                    or axis @ direction < np.cos(np.deg2rad(9))
                ):
                    continue
                if self.roof.buffer(0.035).covers(LineString(z)):
                    out.append(
                        dict(old=old_id, family="snap", previous=seed, points=(z / self.g).tolist())
                    )
        return out

    def eave_joins(self):
        if not self.anchors or not len(self.ridges):
            return []
        tips = np.unique(self.ridges.reshape(-1, 2).round(5), axis=0)
        out = []
        for i, anchor in enumerate(self.anchors):
            delta = tips - anchor.start
            length = np.linalg.norm(delta, axis=1)
            u = delta / length[:, None].clip(0.001)
            angle = u @ anchor.direction
            valid = (angle > 0.86) & (length >= 1.7) & (length <= 16.0)
            rate = (
                2 * length[:, None] * np.abs(field.cross(u[:, None], anchor.sides)) / anchor.widths
            )
            error = np.min(abs(rate - 1), axis=1)
            for j in sorted(np.flatnonzero(valid), key=lambda j: error[j] + 2 * (1 - angle[j]))[:3]:
                line = np.stack((anchor.start, tips[j]))
                if self.roof.buffer(0.035).covers(LineString(line)):
                    out.append(
                        dict(
                            anchor=100000 + i * 4 + len(out),
                            score=0.5,
                            points=(line / self.g).tolist(),
                        )
                    )
        return out

    def offers(self, raw):
        rows = self.graph["lines"]
        olds = {r["id"]: r for r in rows}
        candidates = [
            q
            for r in rows
            if r["kind"] == "valley"
            for q in [*self.snap_ends(r["points"], r["id"]), *self.extensions(r["points"], r["id"])]
        ]
        rule = dict(minimum=0.0, limit=1, snapM=0.45, replaceOpen=True)
        for r in [*raw, *self.eave_joins()]:
            graph = field.apply(self.graph, self.outline, self.g, [r], rule)
            if len(graph["lines"]) == len(rows) and all(
                a["id"] == b["id"] for a, b in zip(rows, graph["lines"], strict=True)
            ):
                continue
            new = next((q for q in graph["lines"] if q["id"] not in olds), None)
            if new is None:
                continue
            remaining = {q["id"] for q in graph["lines"]}
            old = next((q for q in rows if q["id"] not in remaining), None)
            obj = dict(
                old=old["id"] if old else None,
                family="replace" if old else "add",
                points=new["points"],
                confidence=r["score"],
            )
            if old:
                obj["previous"] = old["points"]
            candidates.append(obj)
        unique = {}
        for q in candidates:
            unique.setdefault((q["old"], line_key(q["points"])), q)
        return [q for q in unique.values() if not self.conflicts(q, rows)]


def predictions(x, weights):
    if not len(x):
        return {k: np.empty(0) for k in SCORE_MODES}

    def head(name):
        return {k[len(name) + 1 :]: v for k, v in weights.items() if k.startswith(name + "_")}

    pair = probabilities(x, head("better")) - probabilities(x, head("worse"))
    width = int(weights["evidenceWidth"])
    tail, new, old = (
        x[:, -4 * width : -3 * width],
        x[:, -3 * width : -2 * width],
        x[:, -2 * width : -width],
    )
    nt, nn, no = (probabilities(z, head("onValley")) for z in (tail, new, old))
    cn, co = (probabilities(z, head("complete")) for z in (new, old))
    extend = (2 * (nt * no * nn) ** (1 / 3) - 1) * 0.72 + 0.28 * (cn - co)
    replace = 0.55 * (nn - no) + 0.45 * (cn - co)
    add = 2 * np.sqrt(nn * cn) - 1
    supported = np.select(
        [x[:, 0] > 0.5, x[:, 1] > 0.5, x[:, 3] > 0.5],
        [extend, replace, 0.4 * (nn - no) + 0.6 * (cn - co)],
        default=add,
    )
    measured = np.zeros(len(x))
    for i, family in enumerate(FAMILIES):
        sel = x[:, i] > 0.5
        if sel.any():
            measured[sel] = tree_scores(x[sel], head(family))
    blend = 0.55 * measured + 0.25 * supported + 0.20 * pair
    # An inward-facing corner and the tip of a ridge or hip can describe
    # the opposite ends of a complete valley.
    joins = (new[:, 31] < 0.65) & (new[:, 32] > 0.65) & (new[:, 35] < 0.60)
    return dict(
        pair=pair,
        supported=supported,
        combined=0.48 * pair + 0.52 * supported,
        measured=measured,
        measuredAndImage=blend,
        joined=np.where(joins, blend, -2.0),
    )


def scores(x, weights, options, modes):
    values = predictions(x, weights)
    return [values[modes[q["family"]]][i] for i, q in enumerate(options)]


def movable_faces(surface, selected):
    """Remove the previous face divider before moving a closed crease sideways."""
    base, g = surface.graph, surface.g
    old_rows = {r["id"]: r for r in base["lines"]}
    faces = dict((f["id"], Polygon(f["ring"], f["holes"])) for f in base["roofFaces"])
    moved = False
    for q, r in selected:
        old = old_rows.get(q["old"])
        if old is None or not old.get("faces"):
            continue
        before, after = (np.asarray(z["points"]) for z in (old, r))
        axis, _ = continuity.unit(before)
        if abs(field.cross(after - before[0], axis)).max() * g <= 0.06:
            continue
        if len(old["faces"]) != 2 or any(k not in faces for k in old["faces"]):
            return None
        a, b = (faces[k] for k in old["faces"])
        wall = a.boundary.intersection(b.boundary)
        line = LineString(before)
        merged = a.union(b)
        # Only remove a divider that this crease explains in full. A remaining
        # branch, a courtyard, or an unrelated shared edge must survive a repair.
        if (
            wall.is_empty
            or wall.hausdorff_distance(line) * g > 0.34
            or merged.geom_type != "Polygon"
            or any(merged.boundary.distance(Point(t)) * g > 0.20 for t in after)
        ):
            return None
        pieces = field.parent.trial.close_faces(merged, [merged], [r["points"]], g)
        if len(pieces) != 2:
            return None
        faces.update(zip(old["faces"], pieces, strict=True))
        moved = True
    if not moved:
        return base
    return {
        **base,
        "roofFaces": [
            field.parent.trial.parent.trial.face_data(p, i, g) for i, p in enumerate(faces.values())
        ],
    }


def draw(surface, choices, rule):
    base = surface.graph
    selected = []
    replaced = set()
    for q in sorted(choices, key=lambda r: -r["score"]):
        if q["score"] < rule[q["family"]] or q["old"] in replaced:
            continue
        prior = [r for r in base["lines"] if r["id"] not in replaced]
        newlines = [r for _, r in selected]
        if newlines and surface.conflicts(q, [*prior, *newlines]):
            continue
        if newlines and field.parent.trial.parent.coincide(
            np.array(q["points"]), np.array([r["points"] for r in newlines]), surface.g
        ):
            continue
        old_id = q["old"]
        if old_id is not None:
            replaced.add(old_id)
        row = dict(
            id=old_id if old_id is not None else f"full-valley-{len(selected) + 1}",
            kind="valley",
            points=q["points"],
            score=round(float(np.clip((q["score"] + 1) / 2, 0, 1)), 6),
            decisionScore=round(q["score"], 6),
            source=VERSION,
            faces=[],
        )
        selected.append((q, row))
        if len(selected) == rule["limit"]:
            break
    face_base = movable_faces(surface, selected) if selected else None
    if not selected or face_base is None:
        return {**base, "version": VERSION, "valleySpanChanges": []}
    changes = {q["old"]: r for q, r in selected if q["old"] is not None}
    lines = [changes.get(r["id"], r) for r in base["lines"]] + [
        r for q, r in selected if q["old"] is None
    ]
    region = field.parent.trial.face_graph(
        face_base, surface.outline, surface.g, lines, [r["points"] for _, r in selected]
    )
    return {
        **base,
        **region,
        "version": VERSION,
        "valleySpanChanges": [
            dict(id=r["id"], family=q["family"], previous=q.get("previous"), points=r["points"])
            for q, r in selected
        ],
    }


@lru_cache(maxsize=1)
def load(card, code, weights_digest, prior):
    data = json.loads(card)
    if (data["version"], data["code"], data["weights"], data["prior"]) != (
        VERSION,
        code,
        weights_digest,
        prior,
    ):
        raise ValueError("Full-valley model differs from the registered drawing")
    with np.load(WEIGHTS, allow_pickle=False) as w:
        return data, dict(w)


def registered():
    return load(
        CARD.read_bytes(), earlier.digest(__file__), earlier.digest(WEIGHTS), earlier.registered()
    )


def compute(image, roof, g, base, options, cfg, weights):
    surface = Surface(image, roof, g, base)
    candidates = surface.offers(options)
    ranked = [
        {**q, "score": float(s)}
        for q, s in zip(
            candidates,
            scores(surface.features(candidates), weights, candidates, cfg["scoreModes"]),
            strict=True,
        )
    ]
    graph = draw(surface, ranked, cfg["rules"])
    return {**graph, "checkpointSha256": earlier.digest(CARD)}, ranked


def predict(image, roof, g):
    cfg, weights = registered()
    location, eave = field.registered()
    if location["releaseCode"] != earlier.digest(policy.base.__file__) or location[
        "routeCode"
    ] != earlier.digest(routes.__file__):
        raise ValueError("Endpoint proposal generator changed")
    previous = field.parent.predict(image, roof, g)
    raw = policy.base.options(
        image,
        roof,
        g,
        previous,
        eave,
        policy.base.load_weights(policy.base.ROUTES, location["routeWeights"]),
    )
    return compute(image, roof, g, previous, raw, cfg, weights)[0]
