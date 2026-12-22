"""Look for connected eaves and transverse returns on a common image grid."""

import numpy as np

from .roof_step_chain import DY, WIDTH, M, N


def make_turn_net():
    import torch
    from torch import nn
    from torch.nn import functional as f

    def conv(a, b, stride=1):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
        )

    class TurnNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.start = nn.Sequential(conv(21, 16), conv(16, 16))
            self.middle = nn.Sequential(conv(16, 24, 2), conv(24, 24))
            self.small = nn.Sequential(conv(24, 32, 2), conv(32, 32), conv(32, 32))
            self.up = nn.Sequential(conv(56, 24), conv(24, 24))
            self.final = nn.Sequential(conv(40, 16), nn.Conv2d(16, 12, 1))
            self.register_buffer("row", torch.linspace(-1.0, 1.0, N // 2).reshape(1, 1, N // 2, 1))

        def forward(self, x, logp):
            def join(a, b):
                return torch.cat(
                    (a, f.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)), 1
                )

            # Keep all four native samples, including single-pixel bright trim.
            z = torch.cat(
                ((x - 0.45) * 3, f.pad((logp[:, None] + 8) * 0.20, (M, M), value=-1.6)), 1
            )
            z = f.pixel_unshuffle(z, 2)
            a = self.start(torch.cat((z, self.row.expand(len(x), 1, N // 2, N // 2)), 1))
            b = self.middle(a)
            c = self.small(b)
            d = self.up(join(b, c))
            h = f.pixel_shuffle(self.final(join(a, d)), 2)[:, :, :, M:-M]
            # One location per column, plus visibility of a crossing and its ends.
            return h[:, 0] + 0.45 * logp, h[:, 1], h[:, 2]

    return TurnNet()


def labels(y):
    """Turn annotations are derived only from the surveyed side profiles.

    Segment centres and corners have different targets. A small gradual slope
    or a smooth registration drift must not generate a chain of tiny returns.
    """
    yy = (np.arange(N, dtype="f4") + 0.5 - N / 2) * DY
    xx = np.arange(WIDTH, dtype="f4") + 0.5
    result = np.zeros((len(y), 2, N, WIDTH), dtype=np.uint8)
    for i, p in enumerate(y):
        for at in np.flatnonzero(abs(np.diff(p)) > 0.23):
            lo, hi = sorted(p[at : at + 2])
            dx = np.exp(-0.5 * ((xx - (at + 1)) / 1.55) ** 2)
            dist = np.minimum(abs(yy - lo), abs(yy - hi))
            for j, off in enumerate((np.maximum(0, np.maximum(lo - yy, yy - hi)), dist)):
                field = np.exp(-0.5 * (off / 0.29) ** 2)[:, None] * dx
                np.maximum(result[i, j], np.rint(255 * field).astype(np.uint8), out=result[i, j])
    return result


def turn_fields(net, chips, logp):
    """Average both directions before any peaks or roof geometry are selected."""
    import torch

    with torch.inference_mode():
        x = (
            torch.as_tensor(np.asarray(chips), device=net.row.device, dtype=torch.float32).permute(
                0, 3, 1, 2
            )
            / 255.0
        )
        z = torch.as_tensor(np.asarray(logp), device=net.row.device, dtype=torch.float32)
        a = net(x, z)
        b = net(x.flip(-1), z.flip(-1))
        fields = [(one + rev.flip(-1)) * 0.5 for one, rev in zip(a, b, strict=True)]
        return (
            torch.stack([fields[0].softmax(1), fields[1].sigmoid(), fields[2].sigmoid()], 1)
            .cpu()
            .numpy()
        )


Y = (np.arange(N) + 0.5 - N / 2) * DY


def cut_scores(field):
    """Native-width score for a connector between two candidate fascia rows.

    Counts a single transverse segment even when several adjacent pixels light
    up. There must be evidence at the ends as well as along the span.
    """
    horizontal, vertical, corner = field
    strength = horizontal.max(axis=1) + 0.2 * corner.max(1)
    choose = np.sort(np.argsort(-strength)[:28])
    z = Y[choose]
    a, b = np.minimum.outer(choose, choose), np.maximum.outer(choose, choose)
    v = (vertical[:, :-1] + vertical[:, 1:]) * 0.5
    c = (corner[:, :-1] + corner[:, 1:]) * 0.5
    acc = np.vstack((np.zeros(WIDTH - 1), np.cumsum(v, axis=0)))
    whole = (acc[b + 1] - acc[a]) / (b - a + 1)[:, :, None]
    joints = np.sqrt(c[a] * c[b])
    # Transition evidence is the geometric mean, to discount a strong
    # ridge or parapet line without corresponding corners.
    match = np.sqrt(whole * joints)
    return choose, z, match


def solve(field, width):
    """Find both returns together, with a single straight central eave.

    Enumerate the middle run height. The two outside heights can then be
    maximised independently for each break position. Subtract the straight
    or single-return fit to avoid manufacturing a second step.
    """
    from .roof_step_chain import section

    h, v, c = field
    chosen, depth, match = cut_scores(field)
    # Clip the penalty of a locally weak spot, e.g. a branch or vent.
    likelihood = np.log(0.012 + h[chosen])
    sums = np.column_stack((np.zeros(len(chosen)), np.cumsum(likelihood, 1)))
    base = float(sums[:, -1].max())
    single = base
    x = np.arange(1, WIDTH)
    keep = max(3, min(12, int(np.ceil(WIDTH * 0.62 / width))))
    valid = (x[:, None] >= keep) & (x[None, :] - x[:, None] >= keep) & (x[None, :] <= WIDTH - keep)
    # The signal is a distribution over a spatial band, not a calibrated
    # probability of the whole step. Discount uncertainty in the turn point.
    bridge = 3.5 * np.log(0.08 + match)
    best = None
    for sign in [1, -1]:
        valid_pair = sign * (depth[None, :] - depth[:, None]) > 0.29
        move = np.where(valid_pair[:, :, None], bridge, -np.inf)
        left = sums[:, None, 1:-1] + move
        right = (sums[:, None, -1:] - sums[:, None, 1:-1]) + move.swapaxes(0, 1)
        single = max(
            single,
            float((left.max(0) + sums[:, -1:] - sums[:, 1:-1])[:, keep - 1 : WIDTH - keep].max()),
        )
        left_fit = left.max(0) - sums[:, 1:-1]
        right_fit = right.max(0) + sums[:, 1:-1]
        joint = np.where(valid, left_fit[:, :, None] + right_fit[:, None, :], -np.inf)
        mid, x1, x2 = np.unravel_index(joint.argmax(), joint.shape)
        score = float(joint[mid, x1, x2])
        if not np.isfinite(score) or (best and best[0] >= score):
            continue
        first = left[:, mid, x1].argmax()
        last = right[:, mid, x2].argmax()
        levels = np.asarray([first, mid, last])
        quality = [match[first, mid, x1], match[mid, last, x2]]
        best = (score, levels, np.asarray([x1 + 1, x2 + 1]), np.asarray(quality))
    if best is None:
        return
    score, indices, turns, proof = best
    # Use the local centre of mass within a single mode for subpixel height.
    levels = depth[indices].copy()
    for j, sel in enumerate(np.split(np.arange(WIDTH), turns)):
        p = h[:, sel].mean(1)
        mask = abs(Y - levels[j]) < 0.4
        levels[j] = np.average(Y[mask], weights=p[mask] + 1e-7)
    if min(abs(np.diff(levels))) < 0.22:
        return
    coverage = section(width, turns * width / WIDTH, levels)
    ev = dict(
        route="joint turns",
        gain=score - base,
        second=score - single,
        connections=proof.tolist(),
        span=float(np.ptp(levels)),
        shift=float(np.average(levels, weights=np.diff(np.r_[0, turns, WIDTH]))),
        changes=(turns * width / WIDTH).tolist(),
        levels=levels.tolist(),
    )
    return coverage, ev


def register(q, ls, steps, ev):
    """Measure a common offset on *other* eaves in the source photo.

    Use only long parallel runs corroborated away from the changing side.
    Bound the adjustment so a wall below a gutter cannot drag a whole edge.
    """
    shift = ev["shift"]
    if not 0.09 <= abs(shift) <= 0.92 or not len(ls):
        return steps
    votes = []
    for i in range(2, len(q) - 1):
        a, b = q[i : i + 2]
        if abs(b[1] - a[1]) > 0.20 or abs(b[0] - a[0]) < 1.75:
            continue
        lo, hi = sorted([a[0], b[0]])
        dx = np.ptp(ls[:, :, 0].clip(lo, hi), axis=1)
        offset = ls[:, :, 1].mean(1) - (a[1] + b[1]) * 0.5
        mask = (dx > 1.25) & (np.ptp(ls[:, :, 1], axis=1) < 0.20) & (offset * shift > 0)
        mask &= (abs(offset - shift) < 0.32) & (abs(offset) < 0.95)
        if mask.any():
            idx = np.where(mask, dx * (1 - abs(offset - shift)), 0).argmax()
            votes.append((offset[idx], dx[idx]))
    if not votes:
        return steps
    delta, length = np.asarray(votes).T
    if length.sum() < 2:
        return steps
    direction = np.sign(shift)
    correction = float(
        direction * min(0.70, 0.85 * abs(shift), abs(np.average(delta, weights=length)))
    )
    ev.update(otherEaveM=float(length.sum()), registrationM=correction)
    return steps - [0, correction]


def strength(ev):
    # Test the weakest of the two joins. A very clear first turn cannot
    # compensate for an unsupported second one.
    return float(ev["second"] * min(ev["connections"]))


def proposed(field, q, ls, basis, o, g, rgb, p, limit, *, inspect_fit=False):
    from shapely.geometry import Polygon

    from .roof_association import in_frame
    from .roof_level_support import edge_support
    from .roof_step_chain import join_sides

    choice = solve(field, q[1, 0])
    if choice is None:
        return None, "no connected pair"
    pts, ev = choice
    ev["strength"] = strength(ev)
    if not inspect_fit and (
        ev["strength"] <= limit or ev["gain"] < 15 or min(ev["connections"]) < 0.48
    ):
        return None, "turn evidence"
    # Demand native image segments on at least two distinct edges of
    # the proposed chain. Preserve independent levels and large setbacks.
    observed = np.asarray(edge_support(ls, pts, 1.0, tolerance_m=0.45)[:-1])
    ev["supported"] = observed.tolist()
    if not inspect_fit and ((observed > 0.28).sum() < 2 or observed[::2].max() < 0.35):
        return None, "unconfirmed edges"
    pts = register(q, ls, pts, ev)
    raw = join_sides(q, pts)
    if raw is None:
        return None, "adjacent sides"
    coords = raw @ basis / g + o
    result = Polygon(coords)
    if not result.is_valid or not in_frame(coords, rgb) or result.interiors:
        return None, "invalid join"
    add = result.difference(p).area
    cut = p.difference(result).area
    if not inspect_fit and (
        max(add, cut) > 0.38 * p.area
        or min(add, cut) * g * g < 0.5
        or min(add, cut) < 0.38 * max(add, cut)
    ):
        return None, "unbalanced change"
    ev.update(addedM2=add * g * g, cutM2=cut * g * g)
    return (result, ev), "proposed"


def batch(rows, primary, net, limit, head):
    """Rank every eligible edge independently of the input polygon's origin.

    Rows contain only original RGB, scale, input footprint and optional
    earlier forecast. Survey and local edits never enter the feature path.
    """
    from .roof_association import in_frame
    from .roof_level_support import segments
    from .roof_step_chain import frame, join_sides, pixels, profiles, supported

    options = [[] for _ in rows]
    pending = []

    def flush():
        if not pending:
            return
        chips = [row[1] for row in pending]
        lp = np.maximum(-16, np.log(profiles(primary, chips) + 1.0e-8))
        scores = turn_fields(net, chips, lp)
        for (i, _, context), field in zip(pending, scores, strict=True):
            if field[1].max() < 0.45:
                continue
            p, rgb, g, previous = rows[i]
            answer, _ = proposed(field, *context, g, rgb, p, limit)
            if answer:
                poly, ev = adjust(*context, g, rgb, p, *answer)
                features = evidence(*context, g, rgb, ev)
                if features["end"] < max(0.25, 2 * g):
                    continue
                # Only relax the threshold for an existing step confirmed
                # independently by several perpendicular wall offsets.
                confirmed = previous is not None and "transverseM" in ev
                threshold = head["straightCutoff" if confirmed else "cutoff"]
                score = probability(features, head)
                if score <= threshold:
                    continue
                ev.update(score=score, threshold=threshold, straight=features["tilted"])
                if previous is not None:
                    # A cleaner path may replace a staircase of short runs
                    # on the same side. Never substitute an unrelated edit.
                    if (
                        previous.symmetric_difference(poly).area
                        > 0.65 * p.symmetric_difference(poly).area
                    ):
                        continue
                    ev["supersedes"] = True
                options[i].append((poly, ev))
        pending.clear()

    for i, (p, rgb, g, _previous) in enumerate(rows):
        if (
            p.is_empty
            or not p.is_valid
            or p.geom_type != "Polygon"
            or p.interiors
            or not np.isfinite(g)
            or g <= 0
        ):
            continue
        a = np.asarray(p.exterior.coords[:-1])
        if len(a) < 4 or not in_frame(a, rgb):
            continue
        if not p.exterior.is_ccw:
            a = a[::-1]
        lines = segments(rgb, g)
        if not len(lines):
            continue
        for j, o in enumerate(a):
            r = np.roll(a, -j, axis=0)
            q, basis = frame(r, g)
            if not 3.6 <= q[1, 0] <= 29 or join_sides(q, q[:2]) is None:
                continue
            ls = (lines - o) @ basis.T * g
            if supported(q, ls) > 0.65:
                continue
            pending.append((i, pixels(rgb, g, r), (q, ls, basis, o)))
            if len(pending) >= 48:
                flush()
    flush()
    return [items[0] if len(items) == 1 else None for items in options]


def straight_support(width, ls):
    """How much of this side can a single displaced or tilted eave explain?"""
    dx = np.ptp(ls[:, :, 0], axis=1)
    take = (np.ptp(ls[:, :, 1], axis=1) < 0.25 * dx) & (
        np.ptp(ls[:, :, 0].clip(0, width), axis=1) > 1.2
    )
    z = ls[take]
    if not len(z):
        return 0.0
    drift = z[:, 1] - z[:, 0]
    m = drift[:, 1] / drift[:, 0]
    b = z[:, 0, 1] - m * z[:, 0, 0]
    ok = (abs(b) < 2.25) & (abs(m * width + b) < 2.25)
    if not ok.any():
        return 0.0
    dist = abs(z[None, :, :, 1] - (m[ok, None, None] * z[None, :, :, 0] + b[ok, None, None]))
    agrees = dist.max(2) < 0.23
    xs = (np.arange(60) + 0.5) * width / 60
    span = np.sort(z[:, :, 0], 1)
    visible = (span[:, 0, None] < xs) & (xs < span[:, 1, None])
    return float((agrees @ visible).mean(1).max())


def evidence(q, ls, basis, o, g, rgb, ev):
    """Compare the proposed terrace to a sloped line on the original RGB."""
    from .roof_level_support import edge_support, sample
    from .roof_step_chain import section

    width = q[1, 0]
    pts = section(width, ev["changes"], ev["levels"])
    heights = np.array(ev["levels"])
    sizes = np.diff(pts[:, 0])[::2]
    shift = ev.get("registrationM", 0.0)
    ends = abs(np.array([q[-1, 1], q[2, 1]]) - heights[[0, -1]] + shift)
    support = np.asarray(edge_support(ls, pts, 1.0, tolerance_m=0.24)[:-1])
    straight = straight_support(width, ls)
    across = np.array(ev["supported"])
    dx = np.linspace(0, width, 60)
    y = heights[np.searchsorted(ev["changes"], dx)]
    line = np.polyval(np.polyfit(dx, y, 1), dx)
    residual = np.sqrt(np.mean((y - line) ** 2))

    def contrast(centres):
        offsets = np.linspace(-0.2, 0.2, 5)
        loc = np.array([dx, centres]).T[:, None] + np.array([0, 1]) * offsets[:, None]
        grid = loc @ basis / g + o
        offset = 1.45 * basis[1]
        return np.mean(abs(sample(rgb, grid + offset) - sample(rgb, grid - offset)), axis=2).max(1)

    on = contrast(y)
    tilted = contrast(line)
    change = np.asarray([ev["addedM2"], ev["cutM2"]])
    return dict(
        gain=ev["gain"],
        second=ev["second"],
        weak=min(ev["connections"]),
        strong=max(ev["connections"]),
        span=ev["span"],
        slope=ev["span"] / width,
        tilted=straight,
        net=float(on.mean() - tilted.mean()),
        low=float(np.quantile(on, 0.2)),
        deviation=float(residual),
        relative=float(residual / ev["span"]),
        shift=abs(ev["shift"]),
        offset=abs(ev["shift"]) / ev["span"],
        balance=float(change.min() / change.max()),
        end=float(ends.min()),
        shortest=float(sizes.min()),
        height=float(min(abs(np.diff(heights)))),
        corners=float(support[1::2].max()),
        riser=float(across[1::2].max()),
        match=float(across[::2].mean()),
        matched=float(across[::2].min()),
        edge=float(np.average(support[::2], weights=sizes)),
        margin=float(np.average(support[::2], weights=sizes) - straight),
    )


def probability(features, head):
    values = np.array([features[key] for key in head["keys"]])
    x = np.clip((values - head["mean"]) / head["scale"], -3, 3)
    return float(1 / (1 + np.exp(-np.dot(head["coef"], x) - head["bias"])))


def transverse_offsets(q, ls):
    """Find the same sideways displacement on several undamaged walls."""
    anchors = []
    for i in range(2, len(q) - 1):
        a, b = q[i : i + 2]
        width = abs(b[1] - a[1])
        if abs(b[0] - a[0]) > 0.30 or width < 2.0:
            continue
        lo, hi = sorted([a[1], b[1]])
        span = np.ptp(np.clip(ls[:, :, 1], lo, hi), axis=1)
        shift = ls[:, :, 0].mean(1) - (a[0] + b[0]) * 0.5
        good = (span > 1.6) & (np.ptp(ls[:, :, 0], axis=1) < 0.22) & (abs(shift) < 1.50)
        for j in np.flatnonzero(good):
            anchors.append((i, j, shift[j], span[j]))
    groups = []
    for _, _, offset, _ in anchors:
        close = sorted([x for x in anchors if abs(x[2] - offset) < 0.23], key=lambda x: -x[3])
        votes = []
        for i, j, value, span in close:
            if all(a != i and b != j for a, b, _, _ in votes):
                votes.append((i, j, value, span))
        if len(votes) < 3:
            continue
        _, _, delta, length = np.asarray(votes).T
        groups.append((length.sum(), float(np.average(delta, weights=length)), len(votes)))
    if not groups:
        return
    length, offset, n = max(groups)
    if length < 6 or not 0.22 < abs(offset) < 1.30:
        return
    if any(abs(offset - s) > 0.40 and total > 0.80 * length for total, s, _ in groups):
        return
    return offset, n


def adjust(q, ls, basis, o, g, rgb, p, result, ev):
    """Correct registration only if it improves the fit to the existing roof."""
    from shapely.geometry import Polygon

    from .roof_association import in_frame
    from .roof_step_chain import join_sides, section

    match = transverse_offsets(q, ls)
    if not match:
        return result, ev
    offset, n = match
    turns = np.asarray(ev["changes"]) - offset
    if min(np.diff(np.r_[0, turns, q[1, 0]])) < 0.6:
        return result, ev
    corrected = section(q[1, 0], turns, ev["levels"])
    mean = float(np.average(corrected[::2, 1], weights=np.diff(corrected[:, 0])[::2]))
    if abs(mean) >= 0.65 * abs(ev["shift"]):
        return result, ev
    corrected[:, 1] -= ev.get("registrationM", 0.0)
    raw = join_sides(q, corrected)
    if raw is None:
        return result, ev
    coords = raw @ basis / g + o
    poly = Polygon(coords)
    if not poly.is_valid or not in_frame(coords, rgb):
        return result, ev
    add = poly.difference(p).area
    cut = p.difference(poly).area
    if max(add, cut) > 0.38 * p.area or min(add, cut) < 0.38 * max(add, cut):
        return result, ev
    return poly, dict(
        ev, transverseM=offset, otherSides=n, shift=mean, addedM2=add * g * g, cutM2=cut * g * g
    )
