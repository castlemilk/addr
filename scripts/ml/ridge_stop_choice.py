"""Choose a finite ridge end from an ordered profile of the original aerial and its roof outline."""

import hashlib
import inspect
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from . import merged_crest as parent

OUT = Path("docs/mooroolbark-residential/vicmap-stop-choice")
STRUCTURAL_EAVE = 8
END_MIDPOINT = 9
STEP = 0.24


def prob(weights, x):
    return 1 / (1 + np.exp(-np.clip(parent.endpoint_score(weights, x), -30, 30)))


@dataclass
class Choices:
    points: np.ndarray
    kinds: np.ndarray
    station: np.ndarray
    grid: np.ndarray
    profile: np.ndarray
    features: np.ndarray
    advance: np.ndarray
    eave: np.ndarray
    family: np.ndarray
    outward: np.ndarray


def structural_axis(frame, u):
    """Infer the local wing bearing from its parallel side walls and perpendicular ends."""
    axes = frame.axes.copy()
    axes[np.abs(axes @ u) < 0.60] = parent.geom.normal(axes[np.abs(axes @ u) < 0.60])
    axes *= np.where(axes @ u < 0, -1.0, 1.0)[:, None]
    keep = (axes @ u) > 0.981
    if not keep.any():
        return u, 0.0
    w = frame.lengths[keep] * np.exp(-(((1 - axes[keep] @ u) / 0.013) ** 2))
    direction = parent.unit((axes[keep] * w[:, None]).sum(0))
    return direction, float(w.sum() / frame.lengths.sum())


def fields(frame, positions, u, lines, slot):
    """Sample both faces, their contrast along the crest and true transverse contacts in metres."""
    n = parent.geom.normal(u)
    shifts = np.array([-1.6, -0.95, -0.50, 0, 0.50, 0.95, 1.6])
    along = positions[:, None] + shifts[None, :, None] * u
    across = np.array([-3.1, -2.0, -1.15, -0.65, -0.28, 0, 0.28, 0.65, 1.15, 2.0, 3.1])
    pp = along[:, :, None, :] + across[None, None, :, None] * n
    light = frame.at(frame.light, pp)
    # Normalised bilateral contrast remains meaningful in dark roof shadows.
    L = np.log(0.07 + light)
    mask = frame.at(frame.mask, pp)
    tree = frame.at(frame.crown, pp)
    signed = L[:, :, :5][:, :, ::-1] - L[:, :, 6:]
    clean = (
        (mask[:, :, :5][:, :, ::-1] > 0.48)
        & (mask[:, :, 6:] > 0.48)
        & (tree[:, :, :5][:, :, ::-1] < 0.55)
        & (tree[:, :, 6:] < 0.55)
    )
    out = []
    for ix in (slice(0, 3), slice(3, 4), slice(4, 7)):
        diff = signed[:, ix]
        valid = clean[:, ix]
        for a, b in ((0, 2), (2, 5)):
            valid_ = valid[:, :, a:b]
            obs = diff[:, :, a:b]
            den = np.maximum(1, valid_.sum((1, 2)))
            mean = (obs * valid_).sum((1, 2)) / den
            mag = (abs(obs) * valid_).sum((1, 2)) / den
            out.extend([abs(mean), mag, abs(mean) / (mag + 0.025), valid_.mean((1, 2))])
        narrow = L[:, ix, 4] - L[:, ix, 6]
        off = (abs(L[:, ix, 1] - L[:, ix, 3]) + abs(L[:, ix, 7] - L[:, ix, 9])) * 0.5
        out.extend([abs(narrow.mean(1)), abs(narrow).mean(1) - off.mean(1), tree[:, ix, 5].mean(1)])
    left = signed[:, :3, 1:4].mean((1, 2))
    right = signed[:, 4:, 1:4].mean((1, 2))
    out.extend(
        [
            left * right,
            abs(left) - abs(right),
            frame.at(frame.rim_distance, positions),
            frame.at(frame.crown_distance, positions).clip(0, 9),
        ]
    )
    for seg in (
        frame.observed,
        np.array(
            [
                parent.geom.base.path(line) * frame.g
                for j, line in enumerate(lines)
                if j != slot and len(line["points"]) == 2
            ]
        ).reshape(-1, 2, 2),
    ):
        if not len(seg):
            out.extend([np.zeros(len(positions)) for _ in range(10)])
            continue
        length, vec = parent.geom.base.axes(seg)
        angle = vec @ u
        d = positions[:, None] - seg[None, :, 0]
        t = np.einsum("nki,ki->nk", d, vec)
        sep = np.linalg.norm(d - t.clip(0, length)[..., None] * vec, axis=-1)
        ends = np.linalg.norm(positions[:, None, None] - seg[None], axis=-1)
        direction = np.where((ends.argmin(-1) == 0)[:, :, None], vec, -vec)
        proj = (seg[None] - positions[:, None, None]) @ u
        for sign in (-1, 1):
            aligned = (abs(angle) > 0.975) & (length > 1.0)
            reach = np.maximum(0, (sign * proj).max(-1))
            out.extend(
                [
                    np.max(
                        np.where(aligned, np.exp(-sep / 0.33) * np.minimum(9, reach), 0), axis=1
                    ),
                    np.max(
                        np.where(aligned, np.exp(-sep / 0.70) * np.minimum(9, reach), 0), axis=1
                    ),
                ]
            )
        diagonal = (abs(angle) > 0.15) & (abs(angle) < 0.92)
        side = direction @ n
        anchors = []
        for sign in (-1, 1):
            evidence = (length[None].clip(0, 7) / 4).clip(0, 1) * np.exp(-ends.min(-1) / 0.55)
            anchors.append(np.max(np.where(diagonal & (side * sign > 0.2), evidence, 0), axis=1))
        out.extend(
            [
                *anchors,
                np.minimum(*anchors),
                np.maximum(*anchors),
                np.max(
                    np.where(abs(angle) < 0.4, np.exp(-sep / 0.3) * length.clip(0, 12), 0), axis=1
                ),
                np.max(
                    np.where(abs(angle) < 0.80, np.exp(-sep / 0.3) * length.clip(0, 12), 0), axis=1
                ),
            ]
        )
    return np.stack(out, axis=1)


def wall_gap(frame, p, u):
    """First roof exit on each side of the local crest, including across courtyard wings."""
    n = parent.geom.normal(u)
    dist = np.arange(0.22, min(frame.reach, 30), 0.28)
    widths = []
    for sign in (-1, 1):
        pts = p[:, None, :] + sign * n * dist[None, :, None]
        outside = frame.at(frame.mask, pts) < 0.48
        widths.append(np.where(outside.any(1), dist[outside.argmax(1)], dist[-1]))
    return np.stack(widths, axis=1)


def evidence(frame, lines, slot, end, members):
    path = parent.geom.base.path(lines[slot]) * frame.g
    here, other = path[end], path[1 - end]
    length = np.linalg.norm(here - other)
    if length < 1.05:
        return None
    u = parent.unit(here - other)
    n = parent.geom.normal(u)
    mid = path.mean(0)
    interval = parent.geom.span_at(frame.roof, mid, u, frame.reach)
    if interval is None:
        return None
    lo, hi = interval
    seed_t = length / 2
    if hi - seed_t < 0.22:
        return None
    old = frame.candidates(lines, slot, end, members)
    if old is None:
        return None
    chosen = [
        0,
        *np.flatnonzero((old.distance > 0.18) & (((old.points - mid) @ u) <= hi + 0.07)).tolist(),
    ]
    points = list(old.points[chosen])
    kinds = list(old.kinds[chosen])
    indices = list(chosen)
    wall, agree = structural_axis(frame, u)
    eave = mid + hi * u
    edges = frame.edges
    v = edges[:, 1] - edges[:, 0]
    h = np.einsum("ij,ij->i", eave - edges[:, 0], v) / np.maximum(0.01, frame.lengths**2)
    feet = edges[:, 0] + v * h.clip(0, 1)[:, None]
    section = int(np.linalg.norm(feet - eave, axis=1).argmin())

    def add(pt, kind):
        if (
            (pt - here) @ u < 0.18
            or abs((pt - eave) @ n) > 0.55
            or np.linalg.norm(pt - eave) > 0.70
        ):
            return
        if not frame.roof.buffer(0.07).covers(LineString([mid, pt])):
            return
        if min(np.linalg.norm(pt - q) for q in points) < 0.035:
            return
        points.append(pt)
        kinds.append(kind)
        indices.append(int(np.linalg.norm(old.points - pt, axis=1).argmin()))

    if agree > 0.30 and abs(frame.axes[section] @ u) < 0.55:
        # A visible position at the far end anchors the building-aligned ray.
        anchor = other + 0.50 * length * wall
        extent = parent.geom.span_at(frame.roof, anchor, wall, frame.reach)
        if extent is not None:
            add(anchor + extent[1] * wall, STRUCTURAL_EAVE)
        add(edges[section].mean(0), END_MIDPOINT)
    if len(points) == 1:
        return None
    p = np.asarray(points)
    kind = np.asarray(kinds)
    station = (p - mid) @ u
    grid = np.unique(
        np.r_[np.arange(max(0, seed_t - min(3.0, 0.85 * seed_t)), hi, STEP), hi, seed_t]
    )
    gridpoints = mid + grid[:, None] * u
    allpts = np.vstack([gridpoints, p, other[None], mid[None], eave[None]])
    optical = fields(frame, allpts, u, lines, slot)
    widths = wall_gap(
        frame, mid + np.clip((allpts - mid) @ u, lo + 0.50, hi - 0.50)[:, None] * u, u
    )
    width = widths.sum(1)
    center = np.abs(widths[:, 0] - widths[:, 1]) / (width + 0.1)
    t = (allpts - mid) @ u
    geo = np.column_stack(
        [
            hi - t,
            t - lo,
            (hi - t) / (width + 0.1),
            (t - lo) / (width + 0.1),
            np.minimum(*widths.T),
            np.maximum(*widths.T),
            center,
            (t - seed_t),
            abs((allpts - mid) @ n),
        ]
    )
    sig = np.column_stack((geo, optical))
    count = len(grid)
    far, centre, last = sig[-3:]
    context = np.r_[
        frame.g,
        length,
        hi - lo,
        seed_t + lo,
        hi - seed_t,
        agree,
        abs(frame.axes[section] @ u),
        frame.roof.area / frame.roof.minimum_rotated_rectangle.area,
        frame.lengths[section],
        abs((edges[section].mean(0) - eave) @ n),
        abs((other - mid) @ n),
        len(members),
        np.linalg.norm(eave - other),
        far[:7],
        centre[:7],
        last[:7],
        centre[9:28],
        last[9:28],
    ]

    def tile(values, count):
        return np.broadcast_to(values, (count, len(values)))

    profile = np.column_stack((sig[:count], tile(context, count)))
    s = sig[count : count + len(p)]
    # Optical features at the proposed stop, those at the kept stop, the change and
    # the observed approach describe each alternative conditional on this particular line.
    incumbent = s[0]
    xf = np.column_stack(
        (
            s,
            s - incumbent,
            tile(incumbent, len(p)),
            tile(context, len(p)),
            np.stack([kind == i for i in range(10)], axis=1),
            old.features[indices, :90],
        )
    )
    is_edge = np.array(
        [min(np.linalg.norm(pt - eave), abs(frame.at(frame.rim_distance, pt))) < 0.34 for pt in p]
    )
    family = np.array(
        [
            agree,
            abs(frame.axes[section] @ u),
            abs(far[0]),
            abs(far[1]),
            abs(centre[6]),
            abs(last[6]),
            hi - seed_t,
        ]
    )
    return Choices(
        p,
        kind,
        station,
        grid,
        profile.astype("float32"),
        xf.astype("float32"),
        station - station[0],
        is_edge,
        family,
        u,
    )


def feature_signature():
    parts = [inspect.getsource(f) for f in (structural_axis, fields, wall_gap, evidence)]
    parts.extend(
        (str((STEP, STRUCTURAL_EAVE, END_MIDPOINT)), parent.whole.sha(Path(parent.__file__)))
    )
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


@lru_cache(maxsize=1)
def heads():
    meta = json.loads((OUT / "training.json").read_bytes())
    out = {}
    if meta["engine"] != feature_signature():
        raise ValueError("Stop feature version changed")
    for name, digest in meta["weights"].items():
        p = OUT / (name + ".npz")
        if parent.whole.sha(p) != digest:
            raise ValueError("Stop weights changed")
        with np.load(p, allow_pickle=False) as w:
            out[name] = dict(w)
    return out


@lru_cache(maxsize=1)
def policy():
    card = json.loads((OUT / "selection.json").read_bytes())
    if card["training"] != parent.whole.sha(OUT / "training.json"):
        raise ValueError("Stop selection changed")
    return card["rule"]


def scores(z):
    models = heads()
    continuation = prob(models["continue"], z.profile)
    at = []
    lower = []
    after = []
    for t in z.station:
        # The boundary sample itself can be dark, so score the path just inside the tip.
        reach = z.grid[(z.grid >= z.station[0] - 0.30) & (z.grid <= t - 0.18)]
        if not len(reach):
            reach = np.array([t - 0.32])
        val = np.interp(reach, z.grid, continuation)
        at.append(float(np.interp(t - 0.45, z.grid, continuation)))
        lower.append(float(np.quantile(val, 0.22)))
        after.append(float(np.interp(t + 0.45, z.grid, continuation)))
    return dict(
        rank=prob(models["stop"], z.features),
        risk=prob(models["past"], z.features),
        axis=prob(models["axis"], z.features),
        reach=np.asarray(at),
        path=np.asarray(lower),
        beyond=np.asarray(after),
    )


def families(z):
    # A ridge centred between two parallel sides with its opposite end on an
    # end wall is a safer gable continuation. Other eaves need stronger evidence.
    agreement, orientation, _, opposite_gap, centre_offset, end_offset, _ = z.family
    opposed = (
        agreement > 0.56
        and orientation < 0.33
        and opposite_gap < 0.65
        and centre_offset < 0.40
        and end_offset < 0.48
    )
    return np.where(z.eave, 2 if opposed else 1, 0)


def alternatives(z, s):
    family = families(z)
    value = s["rank"] + 0.20 * s["reach"] + 0.20 * s["path"] - 0.44 * s["risk"]
    value += np.where(z.kinds == STRUCTURAL_EAVE, 0.055 * z.family[0], 0)
    return family, value


def selected(z, s, rule):
    family, value = alternatives(z, s)
    allow = np.zeros(len(z.points), bool)
    for i, r in enumerate(rule):
        allow |= (
            (family == i)
            & (s["rank"] >= r["stop"])
            & (s["risk"] <= r["risk"])
            & (s["axis"] >= r["axis"])
            & (s["path"] >= r["path"])
            & (value - value[0] >= r["gain"])
        )
    allow &= z.advance > 0.18
    idx = int(np.argmax(np.where(allow, value, -np.inf))) if allow.any() else 0
    return idx, value


def choice(z, s, rule):
    return selected(z, s, rule)[0]


def locked_ends(lines, slot, events, mapping):
    source_events = [e for e in events if e.get("action") in ("keep-junction", "withdraw-tail")]
    locked = parent.blocked_ends(lines, slot, source_events, mapping)
    for e in lines[slot].get("crestTerminalReview", {}).get("ends", []):
        i = e["end"]
        points = parent.geom.base.path(lines[slot])
        displacement = (np.asarray(e["selected"]) - e["previous"]) @ parent.unit(
            points[i] - points[1 - i]
        )
        if e["fixedByUpstreamEvidence"] or displacement < -0.05:
            locked[i] = True
    return locked


def options(frame, lines, upstream, events, mapping):
    groups = parent.original_members(upstream, mapping, frame.g)
    for slot, members in groups.items():
        if len(lines[slot]["points"]) != 2:
            continue
        locked = locked_ends(lines, slot, events, mapping)
        for end in (0, 1):
            if locked[end]:
                continue
            z = evidence(frame, lines, slot, end, members)
            if z is not None:
                yield slot, end, z


def proposed(scored, rule):
    for slot, end, z, pred in scored:
        idx, value = selected(z, pred, rule)
        if idx:
            yield float(value[idx] - value[0]), slot, end, z, pred, idx


def double_trace(lines, slot, segment, point, g):
    # Only test the new interval. A separate parallel ridge or a common junction
    # reached from another direction must remain independently drawable.
    for j, line in enumerate(lines):
        if j == slot or line["kind"] != "ridge" or len(line["points"]) != 2:
            continue
        other = parent.geom.base.path(line) * g
        if np.min(np.linalg.norm(other - point, axis=1)) > 0.50:
            continue
        _, offset, angle = parent.whole.overlap(segment, other)
        direction = parent.unit(segment[1] - segment[0])
        size = np.linalg.norm(segment[1] - segment[0])
        stations = (other - segment[0]) @ direction
        coverage = max(0.0, min(size, stations.max()) - max(0.0, stations.min())) / max(size, 1e-8)
        if coverage > 0.82 and offset < 0.32 and angle > 0.992:
            return True
    return False


def render(lines, g, scored, rule):
    return render_moves(lines, g, proposed(scored, rule))


def render_moves(lines, g, proposals):
    out = list(lines)
    moves = []
    for _, slot, end, z, pred, j in sorted(proposals, key=lambda row: (-row[0], row[1], row[2])):
        if double_trace(out, slot, z.points[[0, j]], z.points[j], g):
            continue
        p = list(out[slot]["points"])
        point = (z.points[j] / g).round(6).tolist()
        move = dict(
            inputToParentSlot=slot,
            end=end,
            previousTip=p[end],
            tip=point,
            decision="stop-on-observed-roof",
            source=int(z.kinds[j]),
            advanceM=float(z.advance[j]),
            stopScore=float(pred["rank"][j]),
            overrunScore=float(pred["risk"][j]),
            support=float(pred["path"][j]),
        )
        if pred.get("bearingAdjusted"):
            move["followedExistingBearing"] = True
        if "certificate" in pred:
            move["confirmation"] = pred["certificate"]
        if "wholeWing" in pred:
            move["wholeWing"] = pred["wholeWing"]
        p[end] = point
        line = dict(out[slot], points=p)
        final = [e for e in line.get("inferredEnds", []) if e["end"] != end]
        if final:
            line["inferredEnds"] = final
        else:
            line.pop("inferredEnds", None)
        line["orderedStopReview"] = list(line.get("orderedStopReview", [])) + [move]
        out[slot] = line
        moves.append(move)
    return out, moves


def refine(image, shell, g, upstream, baseline, rule=None):
    lines, events, mapping = baseline
    mapping = {int(k): v for k, v in mapping.items()}
    frame = parent.Frame(image, shell, g)
    scored = [
        (slot, end, z, scores(z))
        for slot, end, z in options(frame, lines, upstream, events, mapping)
    ]
    out, moves = render(lines, g, scored, rule or policy())
    return out, moves, mapping


def trace(image, shell, g, upstream):
    base = parent.trace(image, shell, g, upstream)
    out, events, mapping = refine(image, shell, g, upstream, base)
    return out, base[1] + [dict(action="select-ordered-stop", **e) for e in events], mapping
