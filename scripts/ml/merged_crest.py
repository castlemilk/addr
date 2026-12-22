"""Check both finite ends of a physical roof crest against the registered original photograph."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import crest_junction as parent
from . import crest_tip as prior
from . import natural_crest as geom
from . import natural_crest_model as whole
from .training.train_vicmap_long_folds import endpoint_score

MODEL = Path("docs/mooroolbark-residential/vicmap-merged-crest")
BAR, NODE = 6, 7


@dataclass
class Ends:
    points: np.ndarray
    kinds: np.ndarray
    features: np.ndarray
    distance: np.ndarray


def unit(v):
    return v / max(1e-8, float(np.linalg.norm(v)))


def original_members(lines, mapping, g):
    groups = {}
    for slot, line in enumerate(lines):
        if line["kind"] == "ridge" and len(line["points"]) == 2:
            groups.setdefault(int(mapping[slot]), []).append(geom.base.path(line) * g)
    return groups


class Frame(geom.Frame):
    def __init__(self, image, outline, g):
        super().__init__(image, outline, g)
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        self.lab = cv2.GaussianBlur(lab, (0, 0), 0.8) / np.array([100, 70, 70], dtype=np.float32)

    def at(self, field, p):
        return geom.sample(field, p / self.g)

    def colour(self, p):
        return np.stack([self.at(self.lab[..., j], p) for j in range(3)], axis=-1)

    def transverse(self, p, u):
        """Look for a material change across both shoulders of the crest, away from a chimney or tree."""
        n = geom.normal(u)
        reach = np.array([-3, -2, -1.25, -0.65, 0.65, 1.25, 2, 3])
        feats = []
        for slope in (-0.32, 0, 0.32):
            mid = p[:, None] + reach[None, :, None] * (n + slope * u)
            a = mid - 0.50 * u
            b = mid + 0.50 * u
            valid = (self.at(self.crown, a) < 0.45) & (self.at(self.crown, b) < 0.45)
            delta = self.colour(a) - self.colour(b)
            sides = []
            for js in (slice(0, 4), slice(4, 8)):
                ok = valid[:, js]
                d = delta[:, js] * ok[..., None]
                mean = d.sum(1) / np.maximum(1, ok.sum(1))[:, None]
                sides.append(mean)
            left, right = sides
            common = np.linalg.norm((left + right) * 0.5, axis=1)
            both = np.minimum(np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1))
            coherent = np.einsum("ij,ij->i", left, right) / np.maximum(
                0.0001, np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            )
            mag = np.linalg.norm(delta, axis=-1)
            feats.append(
                np.column_stack(
                    (
                        common,
                        both,
                        coherent,
                        valid.mean(1),
                        np.median(mag, axis=1),
                        np.abs((left + right)[:, 0]) * 0.5,
                    )
                )
            )
        feats = np.stack(feats, axis=1)
        value = (
            feats[:, :, 0]
            * np.sqrt(np.maximum(0, feats[:, :, 1]))
            * (0.55 + 0.45 * feats[:, :, 2])
            * feats[:, :, 3]
        )
        which = value.argmax(1)
        return np.column_stack((feats[np.arange(len(p)), which], value.max(1)))

    def candidates(self, lines, slot, end, members):
        old = prior.options(self, lines, slot, end)
        if old is None:
            return None
        pp, kind, xx = old
        path = geom.base.path(lines[slot]) * self.g
        here, other = path[end], path[1 - end]
        u = unit(here - other)
        n = geom.normal(u)
        length = np.linalg.norm(here - other)
        span = geom.span_at(self.roof, path.mean(0), u, self.reach)
        if span is None:
            return None
        p = list(pp)
        k = list(kind)
        origin = path.mean(0)
        max_t = span[1]
        edge_rows = [(j, q) for j, q in enumerate(lines) if j != slot and len(q["points"]) == 2]
        graph = np.array([geom.base.path(q) * self.g for _, q in edge_rows]).reshape(-1, 2, 2)

        def put(point, source):
            station = (point - origin) @ u
            if station < 0.20 or station > max_t + 0.04 or abs((point - origin) @ n) > 0.48:
                return
            if any(np.linalg.norm(point - q) < max(0.08, self.g * 0.8) for q in p):
                return
            p.append(point)
            k.append(source)

        # Physical crossing of a longitudinal crease with a transverse seam. Both segments
        # have finite support close to their intersection on the original image.
        bars = self.observed
        if len(bars):
            v = self.observed_dir
            sizes = self.observed_length
            den = geom.cross(u, v)
            valid = abs(den) > 0.38
            div = np.where(valid, den, 1.0)
            t = geom.cross(bars[:, 0] - origin, v) / div
            h = geom.cross(bars[:, 0] - origin, u) / div
            uncovered = np.maximum(-h, h - sizes).clip(min=0)
            valid &= (uncovered < 0.85) & (t > 0.20) & (t < max_t - 0.08) & (sizes > 1.4)
            strength = sizes / (1 + uncovered * 2) * abs(den)
            long = np.flatnonzero(
                (abs(v @ u) > 0.985) & (np.abs((bars.mean(1) - origin) @ n) < 0.52) & (sizes > 1.7)
            )
            for i in np.flatnonzero(valid)[np.argsort(-strength[valid])[:6]]:
                q = origin + t[i] * u
                put(q, BAR)
                if not len(long):
                    continue
                w = v[long]
                div2 = geom.cross(w, v[i])
                ok = abs(div2) > 0.28
                hh = geom.cross(bars[i, 0] - bars[long, 0], v[i]) / np.where(ok, div2, 1.0)
                points = bars[long, 0] + hh[:, None] * w
                gap = np.maximum(-hh, hh - sizes[long]).clip(min=0)
                ok &= (gap < 1.4) & (np.linalg.norm(points - q, axis=1) < 0.5)
                if ok.any():
                    rank = np.where(
                        ok,
                        sizes[long] / (1 + gap + 2 * np.linalg.norm(points - q, axis=1)),
                        -np.inf,
                    )
                    put(points[rank.argmax()], NODE)
        p = np.asarray(p)
        k = np.asarray(k, dtype=int)
        old_prob = 1 / (1 + np.exp(-np.clip(endpoint_score(prior.weights(), xx), -30, 30)))
        old_dist = np.linalg.norm(p[:, None] - pp[None], axis=2)
        nearest = old_dist.argmin(1)
        signed = (p - here) @ u

        def const(z):
            return np.full(len(p), z)

        f = [
            const(length),
            signed,
            abs(signed),
            const(lines[slot].get("score", 0.5)),
            const(len(members) > 1),
            const(len(self.edges)),
            const(self.roof.area),
            const(self.roof.area / self.roof.convex_hull.area),
            self.at(self.rim_distance, p),
            const(self.at(self.rim_distance, here)),
            self.at(self.crown_distance, p).clip(0, 10),
            old_prob[nearest],
            const(old_prob[0]),
            old_dist.min(1),
            *[(k == j).astype(float) for j in range(8)],
        ]
        f.extend(self.transverse(p, u).T)
        # A strong colour boundary away from an eave can be a real internal stop.
        # Compare its strength with an ordinary station one metre along the same roof.
        delta0 = f[-1]
        f.append(
            delta0 - np.maximum(self.transverse(p - u, u)[:, -1], self.transverse(p + u, u)[:, -1])
        )
        for a, b in ((other, here), (other, p), (here, p)):
            a = np.broadcast_to(a, p.shape)
            b = np.broadcast_to(b, p.shape)
            stations = a[:, None] + np.linspace(0.04, 0.96, 19)[None, :, None] * (b - a)[:, None]
            f.extend([self.at(self.crown, stations).mean(1), self.at(self.mask, stations).mean(1)])
            for w in (0.26, 0.68):
                lft, rgt = stations - w * n, stations + w * n
                visible = (self.at(self.crown, lft) < 0.5) & (self.at(self.crown, rgt) < 0.5)
                d = self.at(self.light, lft) - self.at(self.light, rgt)
                ct = np.maximum(1, visible.sum(1))
                jump = abs((d * visible).sum(1) / ct)
                total = (abs(d) * visible).sum(1) / ct
                off = np.maximum(
                    *[
                        abs(
                            (
                                (
                                    self.at(self.light, lft + j * n)
                                    - self.at(self.light, rgt + j * n)
                                )
                                * visible
                            ).sum(1)
                            / ct
                        )
                        for j in (-0.95, 0.95)
                    ]
                )
                f.extend((jump, total, jump / (total + 0.02), jump - off))
        for sign in (-1, 1):
            w = p[:, None] + sign * np.array([0.20, 0.45, 0.8, 1.25, 1.9])[None, :, None] * u
            d = self.at(self.light, w - 0.48 * n) - self.at(self.light, w + 0.48 * n)
            f.extend(
                [
                    abs(d.mean(1)),
                    abs(d).mean(1),
                    self.at(self.mask, w).mean(1),
                    self.at(self.crown, w).mean(1),
                ]
            )
        # Wing balance and two independent sides of the terminal junction.
        widths = []
        for sign in (-1, 1):
            dist = np.linspace(0.20, min(22.0, self.reach), 42)
            w = (p - 0.45 * u)[:, None] + sign * dist[None, :, None] * n
            outside = self.at(self.mask, w) < 0.5
            widths.append(np.where(outside.any(1), dist[outside.argmax(1)], dist[-1]))
        f.extend(
            [
                np.minimum(*widths),
                np.maximum(*widths),
                abs(widths[0] - widths[1]) / (widths[0] + widths[1] + 0.1),
            ]
        )
        for seg in (graph, self.observed):
            if len(seg):
                sz, v = geom.base.axes(seg)
                ang = abs(v @ u)
                off = p[:, None] - seg[None, :, 0]
                along = np.einsum("nkd,kd->nk", off, v)
                clipped = along.clip(0, sz)
                dist = np.linalg.norm(off - clipped[..., None] * v, axis=2)
                tips = np.linalg.norm(p[:, None, None] - seg[None], axis=3)
                et = tips.min(2)
                direction = np.where((tips.argmin(2) == 0)[:, :, None], v[None], -v[None])
                side = direction @ n
                crossok = ang < 0.95
                for sign in (-1, 1):
                    good = crossok & (side * sign > 0.15)
                    f.extend(
                        [np.where(good, et, 16).min(1).clip(0, 12), (good & (et < 0.65)).sum(1)]
                    )
                f.extend(
                    [
                        np.where(crossok, dist, 16).min(1).clip(0, 12),
                        np.where(ang < 0.58, sz[None] * np.exp(-dist / 0.35), 0).max(1),
                        np.where(ang > 0.979, sz[None] * np.exp(-dist / 0.40), 0).max(1),
                    ]
                )
            else:
                f.extend([const(12), const(0), const(12), const(0), const(12), const(0), const(0)])
        # Fragment provenance distinguishes an inherited tail from an agreed terminal.
        all_pts = np.asarray(members).reshape(-1, 2, 2) if len(members) else path[None]
        mt = np.sort((all_pts - origin) @ u, axis=1)
        station = (p - origin) @ u
        f.extend(
            [
                np.abs(station[:, None] - mt[:, 1]).min(1),
                np.abs(station[:, None] - mt[:, 1]).max(1),
                ((station[:, None] >= mt[:, 0] - 0.2) & (station[:, None] <= mt[:, 1] + 0.2)).sum(
                    1
                ),
                const(np.ptp(mt[:, 1])),
                (p - origin) @ n,
            ]
        )
        a = np.stack(f, axis=1).astype("float32")
        return Ends(p, k, np.column_stack((a, a - a[0])), signed)


def pair_features(a, b, seed, members):
    """Evaluate finite segment alternatives symmetrically across its two terminal points."""
    ia, ib = np.indices((len(a.points), len(b.points))).reshape(2, -1)
    p = a.points[ia]
    q = b.points[ib]
    u = unit(seed[1] - seed[0])
    length = (q - p) @ u
    # Source fragments are finite measured spans even when one end is faulty.
    m = np.array(members).reshape(-1, 2, 2) if len(members) else seed[None]
    stations = np.sort((m - seed[0]) @ u, axis=1)
    lo = (p - seed[0]) @ u
    hi = (q - seed[0]) @ u
    overlap = np.maximum(
        0, np.minimum(hi[:, None], stations[:, 1]) - np.maximum(lo[:, None], stations[:, 0])
    )
    frac = overlap / np.maximum(stations[:, 1] - stations[:, 0], 0.1)
    size = np.linalg.norm(seed[1] - seed[0])
    da = a.distance[ia]
    db = b.distance[ib]
    basics = np.stack(
        [
            length,
            length / max(size, 0.1),
            np.maximum(da, db),
            np.minimum(da, db),
            abs(da) + abs(db),
            frac.min(1),
            frac.mean(1),
            frac.max(1),
            np.full(len(ia), len(members) > 1),
            np.abs((q - p) @ geom.normal(u)),
        ],
        axis=1,
    )
    # End probability is trained independently, so no fitted training-set score
    # enters this second learner.
    width = a.features.shape[1] // 2
    x = a.features[ia, :width]
    y = b.features[ib, :width]
    return (
        ia,
        ib,
        np.column_stack((basics, np.minimum(x, y), np.maximum(x, y))).astype("float32"),
        length,
    )


@lru_cache(maxsize=1)
def heads():
    meta = json.loads((MODEL / "training.json").read_bytes())
    if meta["engine"] != whole.sha(Path(__file__)):
        raise ValueError("Merged-crest feature definition changed")
    out = []
    for name in ("terminal", "pair"):
        p = MODEL / (name + ".npz")
        if whole.sha(p) != meta["weights"][name]:
            raise ValueError("Merged-crest weights differ")
        with np.load(p, allow_pickle=False) as data:
            out.append(dict(data))
    return out


def predictions(ends, other, seed, members):
    a, b = ends, other
    t, pair = heads()
    end_scores = [
        1 / (1 + np.exp(-np.clip(endpoint_score(t, z.features), -30, 30))) for z in (a, b)
    ]
    ia, ib, x, length = pair_features(a, b, seed, members)
    value = endpoint_score(pair, x).clip(0, 1)
    return ia, ib, length, *end_scores, value


def transverse_stop(options):
    """An internal step needs a two-sided colour change and a second, nearby geometric stop."""
    features = options.features
    offsets = np.linalg.norm(options.points[:, None] - options.points[None, :], axis=-1)
    independent = (options.kinds[:, None] != options.kinds[None, :]) & (options.kinds[None, :] > 1)
    support = np.where(independent, np.exp(-0.5 * (offsets / 0.55) ** 2), 0).max(axis=1)
    common, both, coherence, visible = features[:, 22:26].T
    contrast = np.minimum(common, both)
    boundary = np.clip((contrast - 0.04) / 0.10, 0, 1)
    distinct = np.clip((features[:, 29] + 0.003) / 0.035, 0, 1)
    return (
        boundary
        * distinct
        * np.clip(coherence, 0, 1)
        * visible
        * np.sqrt(support)
        * (options.distance < -0.35)
        * (features[:, 8] > 0.55)
    )


def selection(a, b, seed, pred, rule, merged, locked):
    ia, ib, length, sa, sb, shape = pred
    if merged and rule.get("seam", 0):
        # A fragment's inherited tip can have high prior confidence. Compare it with
        # a crossing seen across both roof faces and independently located in plan.
        sa = sa + rule["seam"] * transverse_stop(a)
        sb = sb + rule["seam"] * transverse_stop(b)
    eligible = length >= max(0.95, np.linalg.norm(seed[1] - seed[0]) * 0.28)
    for side, (choice, e, s) in enumerate(((ia, a, sa), (ib, b, sb))):
        threshold = rule["merged"] if merged else rule["other"]
        improvement = (
            rule.get("mergeRelative", rule["relative"]) * 0.55 if merged else rule["relative"]
        )
        allow = (s >= threshold) & (s - s[0] >= improvement)
        if not merged:
            allow &= e.distance > 0.22
        allow &= abs(e.distance) > 0.13
        allow[0] = True
        eligible &= (choice == 0) if locked[side] else allow[choice]
    objective = (
        0.48 * shape
        + 0.26 * (sa[ia] + sb[ib])
        - 0.0015 * (abs(a.distance[ia]) + abs(b.distance[ib]))
    )
    j = int(np.argmax(np.where(eligible, objective, -np.inf)))
    if not eligible[j] or objective[j] - objective[0] < (
        rule.get("mergeGain", rule["gain"]) * 0.6 if merged else rule["gain"]
    ):
        j = 0
    return int(ia[j]), int(ib[j])


def blocked_ends(lines, slot, events, mapping):
    locked = [False, False]
    ln = lines[slot]
    for e in ln.get("inferredEnds", []):
        if e.get("basis") == "photographed" and e.get("end") in (0, 1):
            locked[e["end"]] = True
    for e in events:
        if mapping[int(e["inputSlot"])] == slot and e["action"] in (
            "keep-junction",
            "withdraw-tail",
        ):
            locked[e["end"]] = True
    return locked


def inspect(frame, drawn, slot, members):
    ends = [frame.candidates(drawn, slot, i, members) for i in (0, 1)]
    if any(e is None for e in ends):
        return None
    seed = geom.base.path(drawn[slot]) * frame.g
    return *ends, seed, predictions(*ends, seed, members)


@lru_cache(maxsize=1)
def policy():
    card = json.loads((MODEL / "selection.json").read_bytes())
    if card["training"] != whole.sha(MODEL / "training.json"):
        raise ValueError("Selection and fitted endpoints differ")
    return card["rule"]


def refine(image, shell, g, upstream, baseline, rule=None):
    lines, events, mapping = baseline
    mapping = {int(k): v for k, v in mapping.items()}
    groups = original_members(upstream, mapping, g)
    frame = Frame(image, shell, g)
    out = list(lines)
    ledger = []
    for slot, members in groups.items():
        if len(lines[slot]["points"]) != 2:
            continue
        merged = len(members) > 1
        locked = blocked_ends(lines, slot, events, mapping)
        results = inspect(frame, lines, slot, members)
        if results is None:
            if merged:
                checks = []
                for end, point in enumerate(lines[slot]["points"]):
                    options = frame.candidates(lines, slot, end, members)
                    checks.append(
                        dict(
                            end=end,
                            previous=point,
                            selected=point,
                            candidates=len(options.points) if options is not None else 0,
                            fixedByUpstreamEvidence=locked[end],
                        )
                    )
                info = dict(
                    outputSlot=slot,
                    mergedFragments=len(members),
                    ends=checks,
                    status="needs-review",
                    reason="Both ends could not be scored together on this outline",
                )
                ledger.append(info)
                out[slot] = dict(lines[slot], crestTerminalReview=info)
            continue
        a, b, seed, pred = results
        i, j = selection(a, b, seed, pred, rule or policy(), merged, locked)
        indices = (i, j)
        record = []
        for end, (options, index, scores) in enumerate(
            zip((a, b), indices, pred[3:5], strict=True)
        ):
            record.append(
                dict(
                    end=end,
                    previous=lines[slot]["points"][end],
                    selected=(options.points[index] / g).round(6).tolist(),
                    candidates=len(options.points),
                    source=int(options.kinds[index]),
                    score=float(scores[index]),
                    beforeScore=float(scores[0]),
                    fixedByUpstreamEvidence=locked[end],
                )
            )
        if not (i or j or merged):
            continue
        info = dict(
            outputSlot=slot, mergedFragments=len(members), ends=record, status="model-estimate"
        )
        ledger.append(info)
        if i or j:
            updated = dict(
                lines[slot],
                points=[
                    r["selected"] if idx else lines[slot]["points"][r["end"]]
                    for r, idx in zip(record, indices, strict=True)
                ],
            )
            # Replace stale terminal provenance only at the specific changed end.
            revised = {r["end"] for r, idx in zip(record, indices, strict=True) if idx}
            old_ends = updated.pop("inferredEnds", [])
            rest = [r for r in old_ends if r["end"] not in revised]
            if rest:
                updated["inferredEnds"] = rest
            info["upstreamEnds"] = old_ends
            updated["crestTerminalReview"] = info
            out[slot] = updated
    return out, ledger, mapping


def trace(image, shell, g, upstream):
    base = parent.trace(image, shell, g, upstream)
    out, checks, mapping = refine(image, shell, g, upstream, base)
    return out, base[1] + [dict(action="check-crest-ends", **r) for r in checks], mapping
