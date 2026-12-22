"""Compare a continuous gable with a pair of real hips or a roof step before the end wall."""

import hashlib
import inspect
import json
from functools import lru_cache

import numpy as np

from . import ridge_axis_owner as owner
from . import ridge_end_wall as wall
from . import ridge_fragment_stop as fragments
from . import ridge_hip_junction as hips
from . import ridge_stop_bearing as bearing
from . import ridge_stop_choice as core

OUT = core.OUT / "wing"


def robust(values):
    return np.quantile(values, (0.20, 0.50, 0.80), axis=-1).ravel()


def sample_plane(frame, p):
    # log luminance measures darker roof faces in relative contrast; chroma helps
    # separate a roof-material change from a cast shadow.
    return np.stack(
        (np.log(0.07 + frame.at(frame.light, p)), *np.moveaxis(frame.colour(p)[..., 1:], -1, 0)),
        axis=-1,
    )


def fan(frame, tip, reverse, perp, width, depth):
    at = tip + depth * reverse
    out = []
    strength = []
    for sign, w in zip((-1, 1), width, strict=True):
        end = tip + sign * w * perp
        d = core.parent.unit(end - at)
        n = core.parent.geom.normal(d)
        q = at + np.linspace(0.14, 0.86, 13)[:, None] * (end - at)
        vals = []
        for offset in (-0.70, 0.0, 0.70):
            left = q + (offset + 0.32) * n
            right = q + (offset - 0.32) * n
            valid = (
                (frame.at(frame.mask, left) > 0.45)
                & (frame.at(frame.mask, right) > 0.45)
                & (frame.at(frame.crown, left) < 0.50)
                & (frame.at(frame.crown, right) < 0.50)
            )
            delta = sample_plane(frame, left) - sample_plane(frame, right)
            if valid.any():
                ds = delta[valid]
                v = np.linalg.norm(np.median(ds, axis=0))
                mag = np.median(np.linalg.norm(ds, axis=1))
                vals.append((v, mag))
            else:
                vals.append((0.0, 0.0))
        val, mag = vals[1]
        strength.append(max(0.0, val - np.mean([vals[0][0], vals[2][0]])))
        out.extend([val, mag, strength[-1]])
    return np.r_[out, min(strength), max(strength)]


def hypothesis(frame, lines, slot, end, z):
    here = z.points[0]
    gable = np.flatnonzero((z.eave) & (z.advance > 0.23))
    if not len(gable):
        return None
    other = core.parent.geom.base.path(lines[slot])[1 - end] * frame.g
    aligned = np.flatnonzero(z.kinds == core.STRUCTURAL_EAVE)
    ray = np.flatnonzero(z.kinds == core.parent.geom.End.EAVE)
    j = int(
        aligned[0] if len(aligned) else ray[0] if len(ray) else gable[np.argmax(z.advance[gable])]
    )
    p = z.points[j]
    u = core.parent.unit(p - other)
    n = core.parent.geom.normal(u)
    if abs((p - here) @ n) > 0.58:
        return None
    length = np.linalg.norm(p - other)
    gap = float((p - here) @ u)
    distances = np.linalg.norm(frame.edges[:, 0] - p, axis=1)
    segment = frame.edges[:, 1] - frame.edges[:, 0]
    t = ((p - frame.edges[:, 0]) * segment).sum(1) / np.maximum(0.01, frame.lengths**2)
    nearest = frame.edges[:, 0] + t.clip(0, 1)[:, None] * segment
    k = int(np.linalg.norm(nearest - p, axis=1).argmin())
    if np.linalg.norm(nearest[k] - p) > 0.36 or abs(frame.axes[k] @ u) > 0.63:
        return None
    terminal = (frame.edges[k] - p) @ n
    widths = np.array([-terminal.min(), terminal.max()])
    if min(widths) < 0.68:
        return None
    W = np.mean(widths)
    station = np.array([0.06, 0.15, 0.28, 0.43, 0.62, 0.82, 1.03, 1.28, 1.58, 1.90]) * min(
        W, 0.5 * length
    )
    offsets = np.array([0.055, 0.14, 0.27, 0.43, 0.63, 0.82])
    center = p - station[:, None] * u
    left = center[:, None] - offsets[None, :, None] * widths[0] * n
    right = center[:, None] + offsets[None, :, None] * widths[1] * n
    a = sample_plane(frame, left)
    b = sample_plane(frame, right)
    obs = (
        (frame.at(frame.mask, left) > 0.48)
        & (frame.at(frame.mask, right) > 0.48)
        & (frame.at(frame.crown, left) < 0.5)
        & (frame.at(frame.crown, right) < 0.5)
    )
    delta = a - b
    mean = delta[:, 1:5].mean(1)
    outer = np.median(mean[-4:], axis=0)
    origin = np.linalg.norm(outer) + 0.025
    features = [
        np.r_[
            length,
            W,
            widths.min() / widths.max(),
            gap,
            gap / W,
            length / W,
            z.family[0],
            z.family[1],
            z.family[3],
            z.family[4:6],
            frame.g,
            len(frame.edges),
            frame.roof.area,
            frame.roof.convex_hull.area / frame.roof.area,
            distances.min(),
        ]
    ]
    for ids in (slice(0, 3), slice(3, 6), slice(6, 10)):
        q = delta[ids]
        good = obs[ids]
        fits = q[good] if good.any() else np.zeros((1, 3))
        side = np.median(fits, axis=0)
        abs_i = np.abs(fits[:, 0])
        # One-sided hips, equipment and shadows can give large isolated edges;
        # compare the two planes on a full cross-section and on its outer shoulders.
        lp = a[ids, :, 0]
        rp = b[ids, :, 0]
        transverse = abs(np.diff(0.5 * (lp + rp), axis=0)).mean(1)
        features.append(
            np.r_[
                robust(abs_i),
                np.linalg.norm(side),
                side @ outer / origin,
                good.mean(),
                (abs(side[0]) + 0.03) / (abs(outer[0]) + 0.05),
                np.median(abs(lp[:, :3].mean(1) - lp[:, 3:].mean(1))),
                np.median(abs(rp[:, :3].mean(1) - rp[:, 3:].mean(1))),
                np.quantile(transverse, 0.75),
                np.median((lp + rp) * 0.5),
            ]
        )
    fans = np.stack(
        [fan(frame, p, -u, n, widths, v) for v in (max(0.40, gap), 0.45 * W, 0.78 * W, W, 1.25 * W)]
    )
    features.extend([fans[0], fans[1:].min(0), fans[1:].max(0), fans.mean(0)])
    # Rating the same image against full-gable and hipped-end geometry gives a
    # second decision that does not inherit local confidence in the incoming tip.
    barrier = frame.transverse(
        np.stack((here, p - 0.55 * u, p - 0.50 * W * u, p - 0.90 * W * u)), u
    )
    features.append(
        np.r_[
            barrier[:, 0],
            barrier[:, 1],
            barrier[:, 2],
            barrier[:, -1],
            np.std(mean[:4, 0]),
            np.std(mean[-5:, 0]),
        ]
    )
    # Novel fold evidence can still anchor an internal stop. Distinguish opposite
    # diagonal branches from a single short, shadow-aligned line.
    joins = core.parent.parent.contacts(frame, lines, slot, end)
    lefts = [q for q in joins if q["side"] < 0]
    rights = [q for q in joins if q["side"] > 0]
    features.append(
        np.r_[
            min((q["gapM"] for q in lefts), default=3.0),
            min((q["gapM"] for q in rights), default=3.0),
            max((q["lengthM"] for q in lefts), default=0.0),
            max((q["lengthM"] for q in rights), default=0.0),
        ]
    )
    return j, np.concatenate(features).astype("float32")


def feature_signature():
    funcs = (robust, sample_plane, fan, hypothesis)
    return hashlib.sha256("".join(inspect.getsource(f) for f in funcs).encode()).hexdigest()


@lru_cache(maxsize=1)
def heads():
    card = json.loads((OUT / "training.json").read_bytes())
    if card["engine"] != feature_signature():
        raise ValueError("Roof wing features changed")
    result = {}
    for key, digest in card["weights"].items():
        f = OUT / (key + ".npz")
        if core.parent.whole.sha(f) != digest:
            raise ValueError("Wing weights differ")
        with np.load(f, allow_pickle=False) as w:
            result[key] = dict(w)
    return result


@lru_cache(maxsize=1)
def policy():
    p = json.loads((OUT / "selection.json").read_bytes())
    if p["training"] != core.parent.whole.sha(OUT / "training.json"):
        raise ValueError("Gable rule changed")
    return p["rule"]


def ratings(z, j, x):
    w = heads()
    gable = core.prob(w["gable"], x[None])[0]
    reliability = core.prob(w["axis"], x[None])[0]
    # A short gap at a broad, approximately centred end wall is a poor fit to a
    # conventional hip. This prior shrinks to zero at asymmetric and oblique ends.
    width, balance, ratio = x[1], x[2], x[4]
    regular = (
        np.clip((balance - 0.52) / 0.40, 0, 1)
        * np.clip((0.46 - ratio) / 0.32, 0, 1)
        * np.clip((0.55 - x[7]) / 0.45, 0, 1)
        * np.clip((x[6] - 0.58) / 0.34, 0, 1)
        * np.clip((0.65 - x[8]) / 0.55, 0, 1)
    )
    return np.array([gable, reliability, regular, width, ratio])


def decide(z, s, main, j, r, wing):
    old_idx, value = core.selected(z, s, main)
    if r is None:
        return old_idx, value
    gable, axis, regular, _, ratio = r
    v = gable + wing["prior"] * regular
    accepted = (
        v >= wing["gable"]
        and axis >= wing["axis"]
        and s["path"][j] >= wing["path"]
        and ratio <= wing["reach"]
    )
    if accepted:
        # A winning roof-form hypothesis selects its own physical wall. Compete
        # among fragments using a comparable improvement score.
        value = value.copy()
        value[j] = max(value[j], value[0] + max(0.12, v - wing["gable"] + 0.25))
        return j, value
    if old_idx and z.eave[old_idx] and gable < wing["veto"]:
        return 0, value
    return old_idx, value


def corroboration(z, s, j, r):
    """Score independent reasons to complete a crest after the first selector abstains."""
    _, value = core.alternatives(z, s)
    options = []
    if r is not None:
        gable, axis, regular, _, _ = r
        if regular > 0.14 and gable > 0.36 and min(s["axis"][j], axis) > 0.30:
            # Centred crest in the opposite wall and long side eaves independently
            # constrain the bearing. Require actual support on both roof planes.
            confidence = float((gable * axis * s["axis"][j] * regular * s["path"][j]) ** 0.2)
            options.append((0, j, confidence))
    near = np.where(z.eave & (z.advance > 0.23) & (value > value[0] + 0.08))[0]
    if len(near):
        k = int(near[np.argmax(value[near])])
        # The plane comparison and local stop detector must place the end at the
        # same station. Across a notch, retain the intervening physical stop.
        if (
            r is not None
            and np.linalg.norm(z.points[j] - z.points[k]) <= 0.55
            and s["risk"][k] < 0.42
        ):
            gable, axis = r[:2]
            if min(gable, s["rank"][k]) > 0.35 and min(axis, s["axis"][k]) > 0.13:
                confidence = float(
                    (
                        gable
                        * axis
                        * s["rank"][k]
                        * (1 - s["risk"][k])
                        * s["path"][k]
                        * max(axis, s["axis"][k])
                    )
                    ** (1 / 6)
                )
                options.append((1, k, confidence))
        # A vertex can be too short or oblique for the two-plane wing hypothesis.
        # In that case, require the optical tip, finite path and eave direction.
        if r is None and z.family[0] > 0.65 and s["risk"][k] < 0.20:
            confidence = float(
                (s["rank"][k] * s["axis"][k] * s["path"][k] * (1 - s["risk"][k]) * z.family[0])
                ** 0.2
            )
            options.append((2, k, confidence))
    return options


def at_true_wall(options, witness):
    if witness is None or witness["visible"] < 0.65 or witness["contrast"] < 0.10:
        return []
    # A parcel boundary between continuous tiles can look like a square gable
    # in the map. Demand a visible break on both shoulders of the same wall.
    material = min(1.0, witness["contrast"] / 0.40)
    strength = material**1.5 * witness["physical"] ** 0.5
    return [(arm, j, float((conf**3 * strength) ** 0.2)) for arm, j, conf in options]


@lru_cache(maxsize=1)
def agreement_policy():
    card = json.loads((OUT / "agreement.json").read_bytes())
    sha = core.parent.whole.sha
    if card["prior"] != sha(OUT / "selection.json") or card["geometry"] != feature_signature():
        raise ValueError("Endpoint corroboration inputs differ")
    if card["wall"] != sha(OUT / "wall.json"):
        raise ValueError("Eave witness changed")
    return card["thresholds"]


def corroborated(option, value, choices, thresholds):
    if option:
        return option, value, None
    pool = [(c - thresholds[arm], arm, j, c) for arm, j, c in choices if c >= thresholds[arm]]
    if not pool:
        return 0, value, None
    margin, arm, j, c = max(pool)
    value = value.copy()
    value[j] = max(value[j], value[0] + 0.15 + margin)
    return (
        j,
        value,
        dict(
            evidence=("opposite-gable", "wall-and-two-planes", "optical-eave")[arm],
            agreement=float(c),
        ),
    )


def choose_final(z, s, idx, value, certificate, r, witness, fragments_, cut):
    if not idx and fragments_:
        j, agreement, p, span = max(fragments_, key=lambda q: q[1])
        if agreement >= cut:
            idx = j
            value = value.copy()
            value[j] = max(value[j], value[0] + 0.17 + agreement - cut)
            certificate = dict(
                evidence="collinear-crest",
                agreement=agreement,
                fragmentScore=p,
                sharedSpanSupport=span,
            )
    if not idx or not z.eave[idx]:
        return idx, value, certificate
    path = s["path"][idx]
    risk = s["risk"][idx]
    # A low-confidence stop can cross a real cut in the roof. Overturn it only
    # if a centred through-gable, both illuminated shoulders and the wall agree.
    strong = (
        r is not None
        and r[2] > 0.50
        and witness is not None
        and witness["contrast"] > 0.35
        and witness["visible"] >= 0.65
        and path > 0.36
    )
    if path < 0.15 or (risk > 0.50 and not strong):
        return 0, value, None
    if (
        witness is None
        or witness["visible"] < 0.65
        or (witness["physical"] < 0.35 and witness["contrast"] < 0.28)
    ):
        return 0, value, None
    return idx, value, certificate


def refine(
    image, shell, g, upstream, baseline, rule=None, *, apply_ownership=True, preserve_bearing=True
):
    lines, events, mapping = baseline
    mapping = {int(k): v for k, v in mapping.items()}
    f = core.parent.Frame(image, shell, g)
    proposals = []
    for slot, end, z in core.options(f, lines, upstream, events, mapping):
        s = core.scores(z)
        h = hypothesis(f, lines, slot, end, z)
        j, r = (0, None) if h is None else (h[0], ratings(z, *h))
        i, value = decide(z, s, core.policy(), j, r, rule or policy())
        witness = wall.ratings(wall.features(f, z))
        votes = at_true_wall(corroboration(z, s, j, r), witness)
        i, value, cert = corroborated(i, value, votes, agreement_policy())
        observed = fragments.observations(f, lines, slot, z) if not i else []
        supporting = fragments.proposals(z, s, observed, witness)
        i, value, cert = choose_final(
            z, s, i, value, cert, r, witness, supporting, fragments.threshold()
        )
        if i:
            i, value, cert = hips.cap(
                z, s, i, value, cert, hips.crossing(lines, slot, end, g), hips.threshold()
            )
        if i:
            if cert is not None:
                s = dict(s, certificate=dict(cert, endWall=witness))
            if r is not None and i == j:
                s = dict(
                    s,
                    wholeWing=dict(
                        gableScore=float(r[0]),
                        axisScore=float(r[1]),
                        shapePrior=float(r[2]),
                        gapToHalfWidth=float(r[4]),
                    ),
                )
            proposals.append((float(value[i] - value[0]), slot, end, z, s, i))
    if proposals and apply_ownership:
        owners = owner.evidence(lines, f)
        vetted = []
        for priority, slot, end, z, s, j in proposals:
            path = core.parent.geom.base.path(lines[slot]) * g
            if owner.keep(
                owners, slot, z.advance[j], np.linalg.norm(path[1] - path[0]), owner.threshold()
            ):
                vetted.append((priority, slot, end, z, s, j))
        proposals = vetted
    if preserve_bearing and proposals:
        constrained = []
        for priority, slot, end, z, s, j in proposals:
            k = bearing.along_ray(z, j, g, bearing.rule())
            if k:
                if k != j:
                    s = dict(s, bearingAdjusted=True)
                constrained.append((priority, slot, end, z, s, k))
        proposals = constrained
    out, edits = core.render_moves(lines, g, proposals)
    return out, edits, mapping


def trace(image, shell, g, upstream):
    previous = core.parent.trace(image, shell, g, upstream)
    out, moves, mapping = refine(image, shell, g, upstream, previous)
    return out, previous[1] + [dict(action="choose-wing-stop", **v) for v in moves], mapping
