"""Local roof, eave and hip evidence for an outward patch. Never mutates the input."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCALE = 0.19


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class RoofEvidence(nn.Module):
    """Aerial pixels only. The detector shape and patch do not enter the network."""

    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([block(3, 12), block(12, 20), block(20, 32), block(32, 48)])
        self.middle = block(48, 64)
        self.dec = nn.ModuleList([block(112, 40), block(72, 28), block(48, 16), block(28, 12)])
        self.out = nn.Conv2d(12, 3, 1)

    def forward(self, x):
        stash = []
        for stage in self.enc:
            x = stage(x)
            stash.append(x)
            x = F.max_pool2d(x, 2)
        x = self.middle(x)
        for stage, skip in zip(self.dec, reversed(stash), strict=True):
            x = stage(torch.cat([F.interpolate(x, scale_factor=2), skip], dim=1))
        return self.out(x)


@torch.inference_mode()
def maps(net, rgb, g):
    """Return probabilities in the same pixel frame as the candidate polygons."""
    h, w = rgb.shape[:2]
    pic = cv2.resize(rgb, None, fx=g / SCALE, fy=g / SCALE, interpolation=cv2.INTER_AREA)
    a, b = pic.shape[:2]
    x = cv2.copyMakeBorder(pic, 8, 8 + (-a) % 16, 8, 8 + (-b) % 16, cv2.BORDER_REFLECT_101)
    t = torch.from_numpy(x).float().permute(2, 0, 1) / 127.5 - 1
    z = net(t[None]).sigmoid()[0].permute(1, 2, 0).numpy()[8 : 8 + a, 8 : 8 + b]
    return cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)


def lookup(grid, xy):
    n = xy.shape[0]
    return cv2.remap(
        grid,
        xy.reshape(n, -1, 2).astype("f4"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(*xy.shape[:-1], -1)


def design(rgb, g, options, field):
    """Evaluate the existing seam, proposed perimeter and incoming diagonal together.

    Photo offsets are features only. Never move scored vertices or a reference.
    Edge evidence is compared over an actual span, not at a single bright pixel.
    """
    from .roof_missing_wings import unit

    n = len(options)
    if not n:
        raise ValueError("Empty options")
    pts = np.stack(
        [np.vstack([p.points, p.points[-1]]) if len(p.points) == 3 else p.points for p in options]
    )
    wing = np.array([p.kind == "wing" for p in options])
    tri = np.array([len(p.points) == 3 for p in options])
    d = np.roll(pts, -1, 1) - pts
    centres = pts.mean(1)
    normal = unit(d[:, :, [1, 0]] * [-1, 1])
    normal *= np.sign((normal * (centres[:, None] - pts)).sum(-1, keepdims=True))
    # Grid inside the actual addition, including triangles via bilinear interpolation.
    f = np.linspace(0.1, 0.90, 8)[None, :, None]
    u = pts[:, 0, None] + d[:, 0, None] * f
    v = pts[:, 3, None] - d[:, 2, None] * f
    inside = u[:, :, None] + (v - u)[:, :, None] * f
    grid = np.concatenate([field, np.asarray(rgb, np.float32) / 255], axis=2)
    interior = lookup(grid, inside).reshape(n, -1, 6)
    vec = [
        wing[:, None],
        tri[:, None],
        interior.mean(1),
        interior.std(1),
        (interior[:, :, :3] > 0.6).mean(1),
        np.sort(interior[:, :, :3], 1)[:, [6, 57]].reshape(n, -1),
    ]
    # Test a coherent offset along each side, limiting the search to 1.25 m.
    along = np.linspace(0.075, 0.925, 13)[None, None, :, None]
    origins = pts[:, :, None] + along * d[:, :, None]
    steps = np.arange(-14, 15) * 0.125
    tracks = origins[:, :, :, None] + normal[:, :, None, None] * (steps / g)[:, None]
    pix = lookup(grid, tracks)
    cut = pix[:, :, :, 6:-6].mean(2)
    delta = pix[:, :, :, 9:-3] - pix[:, :, :, 3:-9]
    narrow = pix[:, :, :, 7:-5] - pix[:, :, :, 5:-7]

    def contrast(delta):
        color = delta[..., 3:]
        return np.stack(
            [
                np.linalg.norm(color.mean(2), axis=-1),
                np.linalg.norm(color, axis=-1).mean(2),
                np.abs(color.mean(4)).mean(2),
                delta[..., 0].mean(2),
            ],
            axis=-1,
        )

    profile = np.concatenate([cut[..., :3], contrast(delta), contrast(narrow)], axis=-1)
    support = (
        profile[..., 1]
        + 0.68 * profile[..., 3]
        + 0.35 * profile[..., 6]
        + 0.35 * profile[..., 7]
        - 0.19 * np.abs(steps[6:-6])
    )
    j = support.argmax(2)
    at = np.arange(n)[:, None], np.arange(4)[None, :], j
    stats = np.concatenate(
        [
            profile[:, :, 8],
            profile[at],
            profile.max(2),
            profile.min(2),
            support.max(2)[..., None],
            pix[:, :, :, 1:8, :3].mean((2, 3)),
            pix[:, :, :, -8:-1, :3].mean((2, 3)),
        ],
        2,
    )
    stats[tri, 2] = stats[tri, 3]
    sides = np.stack(
        [
            stats[:, 0],
            stats[:, 1],
            np.where(wing[:, None], stats[:, 2], (stats[:, 0] + stats[:, 1]) * 0.5),
        ],
        axis=1,
    )
    seam = np.stack([stats[:, 3], np.where(wing[:, None], stats[:, 3], stats[:, 2])], axis=1)
    vec.extend(
        [
            sides.mean(1),
            sides.min(1),
            sides.max(1),
            seam.mean(1),
            seam.max(1),
            sides.mean(1) - seam.mean(1),
            sides.min(1) - seam.max(1),
        ]
    )
    # A hipped wing often supplies a diagonal running from its outside corner
    # into the existing plane. Measure the two possible ends independently.
    diag = []
    for i in (1, 2):
        a = (i - 1) % 4
        tip = pts[:, i]
        direction = unit(normal[:, a] + normal[:, i])
        perp = direction[:, [1, 0]] * [-1, 1]
        ray = tip[:, None] + direction[:, None] * np.linspace(0.2, 3.25, 16)[None, :, None] / g
        strip = lookup(
            grid, ray[:, :, None] + perp[:, None, None] * (np.arange(-9, 10) * 0.125 / g)[:, None]
        )
        gradient = strip[:, :, 4:, 3:] - strip[:, :, :-4, 3:]
        contrast_mag = np.linalg.norm(gradient.mean(1), axis=-1)
        ridge = strip[:, :, 2:-2, :3].mean(1)
        summary = np.column_stack(
            [
                ridge.mean(1),
                ridge.max(1),
                contrast_mag.max(1),
                contrast_mag.mean(1),
                (contrast_mag - 0.035 * np.abs(np.arange(-7, 8))).max(1),
            ]
        )
        diag.append(summary)
    vec.extend([diag[0], np.where(wing[:, None], diag[1], diag[0])])
    return np.column_stack(vec).astype("f4")


def corner_support(rgb, g, options):
    """Fit the two visible legs and a diagonal at a common eave corner.

    Search normal offsets on each side. Intersect them to derive the only
    admissible offset for the hip. Do not independently slide a diagonal
    onto a convenient shadow. Output is evidence, never a coordinate edit.
    """
    from .roof_missing_wings import unit

    points = np.stack(
        [np.vstack([p.points, p.points[-1]]) if len(p.points) == 3 else p.points for p in options]
    )
    wing = np.array([p.kind == "wing" for p in options])
    q = np.vstack((points[:, :3], points[wing, 1:4]))
    ctr = q[:, 1]
    u = unit(q[:, 0] - ctr)
    v = unit(q[:, 2] - ctr)
    vectors = np.stack([u, v, unit(u + v)], axis=1)
    normals = unit(vectors[:, :, [1, 0]] * [-1, 1])
    normals[:, 0] *= np.sign((normals[:, 0] * v).sum(1))[:, None]
    normals[:, 1] *= np.sign((normals[:, 1] * u).sum(1))[:, None]
    normals[:, 2] = unit(v - u)
    lengths = np.linalg.norm(q[:, [0, 2]] - ctr[:, None], axis=-1) * g
    spans = np.column_stack((np.clip(lengths, 1.3, 4.5), np.full(len(q), 3.25)))
    ray = (
        ctr[:, None, None]
        + vectors[:, :, None]
        * (0.23 + np.linspace(0, 0.90, 18)[None, None, :, None] * spans[:, :, None, None])
        / g
    )
    spacing = 0.125
    delta = np.arange(-19, 20) * spacing
    cols = (
        lookup(rgb, ray[:, :, :, None] + normals[:, :, None, None] * (delta / g)[:, None]).astype(
            "f4"
        )
        / 255
    )
    strengths = []
    for r in (1, 3):
        response = cols[:, :, :, 5 + r : 34 + r] - cols[:, :, :, 5 - r : 34 - r]
        mag = np.linalg.norm(response, axis=-1)
        signed = np.linalg.norm(response.mean(2), axis=-1)
        # Downweight a large spike contributed by one object.
        strengths.append(
            0.52 * signed
            + 0.24 * np.minimum(mag, 0.6).mean(2)
            + 0.24 * np.partition(mag, 5, axis=2)[:, :, 5]
        )
    strength = np.maximum(strengths[0], strengths[1] * 0.76)
    z = delta[6:-6]
    diff = (z[:, None] - z[None, :]) / np.sqrt(2)
    idx = np.clip(np.rint(14 + diff / spacing).astype(int), 0, 28)
    leg1 = strength[:, 0, 1:-1, None]
    leg2 = strength[:, 1, None, 1:-1]
    diag = strength[:, 2, idx]
    dist = np.hypot(z[:, None], z[None, :])
    joint = (np.minimum(leg1, leg2) + 0.3 * (leg1 + leg2) + np.minimum(diag, 0.35)) / (
        1 + 0.4 * dist
    )
    a, b = np.unravel_index(joint.reshape(len(q), -1).argmax(1), dist.shape)
    rows = np.arange(len(q))
    pair = np.stack([leg1[rows, a, 0], leg2[rows, 0, b]], axis=1)
    info = np.column_stack(
        [
            pair.min(1),
            pair.max(1),
            diag[rows, a, b],
            joint[rows, a, b],
            dist[a, b],
            strength[:, :, 14],
            strength.max(2),
            strength.mean(2),
            strength.std(2),
            np.maximum(0, strength.max(2) - strength.mean(2)),
            np.min(strength[:, :, 10:19].max(2), 1),
        ]
    )
    first = info[: len(options)]
    other = first.copy()
    other[wing] = info[len(options) :]
    return np.column_stack([np.minimum(first, other), np.maximum(first, other)]).astype("f4")


def features(rgb, g, options, field):
    return np.concatenate((design(rgb, g, options, field), corner_support(rgb, g, options)), axis=1)


def choose(scores, types, floors):
    """Compete against leaving the whole roof unchanged. Allow one patch only."""
    if len(scores) == 0:
        return None
    floors = np.asarray(floors)[np.asarray(types, dtype=int) - 1]
    eligible = scores >= floors
    if not eligible.any():
        return None
    return int(np.where(eligible, scores, -np.inf).argmax())


def predict(net, weights, rgb, roof, g):
    from scipy.special import expit

    from .roof_interior_valleys import logits
    from .roof_missing_wings import proposals

    options = proposals(rgb, roof, g)
    if not options:
        return [], np.empty(0), None, np.empty((0, 0))
    x = features(rgb, g, options, maps(net, rgb, g))
    scores = expit(logits(x, weights))
    idx = choose(scores, [1 if z.kind == "corner" else 2 for z in options], weights["floors"])
    return options, scores, idx, x


def supported_hip(x):
    # Majority roof support plus all three arms at one physical intersection.
    # This branch is optional. A flat roof is never required to have a hip.
    return (x[:, 0] == 0) & (x[:, 2] > 0.5) & (x[:, -42] > 0.1) & (x[:, -40] > 0.1)


def aligned_detector(outline, detector):
    """Only allow a second outline that describes substantially the same roof."""
    if detector is None or detector.is_empty or not detector.is_valid or not outline.is_valid:
        return False
    common = outline.intersection(detector).area
    return common > 0.5 * (outline.area + detector.area - common)


def restore_eave(p, patch, detector, g):
    """Verify a lost projection against the original, pre-simplification trace.

    The trace may also outline vegetation or a neighbouring structure. Require
    substantial support away from the existing eave and a matching outer span.
    """
    from shapely.geometry import LineString, Polygon

    if patch.kind != "wing" or p.interiors or not aligned_detector(p, detector):
        return False
    candidate = Polygon(patch.points)
    observed = candidate.intersection(detector)
    if observed.area < 0.95 * candidate.area:
        return False
    if observed.difference(p.buffer(0.25 / g)).area * g * g < 2:
        return False
    front = LineString(patch.points[1:3])
    return front.intersection(detector.boundary.buffer(0.5 / g)).length > 0.5 * front.length


def detached_wing(patch, detector, g):
    """An edge on a neighbouring cover can mimic a wing on the current roof.

    If the detector excludes nearly all of the addition, require the main
    roof to reach most of the proposed join within the eave tolerance.
    Pass only a frame-checked detector for the same roof.
    """
    from shapely.geometry import LineString, Polygon

    if patch.kind != "wing":
        return False
    wing = Polygon(patch.points)
    if detector.intersection(wing).area >= 0.1 * wing.area:
        return False
    join = LineString(patch.points[[0, -1]])
    return join.intersection(detector.buffer(0.25 / g)).length < 0.5 * join.length


def verified_scores(x, scores, previous, old_floors, floors, policy, contradicted=None):
    """Retain earlier winners unless *both* the eave and the detector disagree.

    A weak eave on its own is common in shade. With no independent detector
    measurement preserve the old decision, including its cross-type margin.
    """
    types = x[:, 0].astype(int)
    cut = old_floors[types]
    margin = (previous - cut) / np.maximum(1e-9, 1 - cut)
    keep = margin > 0
    if contradicted is not None:
        keep &= ~((x[:, -42] <= 0.10) & (scores <= floors[types]) & contradicted)
    paired = (scores > floors[types]) & (previous > 0.5) & (x[:, 2] > 0.5)
    hip = (scores > policy["hipFloor"]) & supported_hip(x) & (x[:, -39] > policy["jointFloor"])
    # Existing winners rank above any new proposals.
    ranked = np.where(keep, 1 + margin, np.where(hip | paired, scores, -1.0))
    return ranked, hip, paired


def decide(x, scores, previous, old_floors, floors, policy, outline, options, guide, g):
    if not len(options):
        return None, "keep"
    contradicted = None
    if aligned_detector(outline, guide):
        from shapely.geometry import Polygon

        contradicted = np.zeros(len(options), dtype=bool)
        for i in np.flatnonzero(previous > old_floors[x[:, 0].astype(int)]):
            patch = Polygon(options[i].points)
            contradicted[i] = guide.intersection(patch).area < 0.1 * patch.area
    ranked, hip, paired = verified_scores(
        x, scores, previous, old_floors, floors, policy, contradicted
    )
    if contradicted is not None:
        for i in np.flatnonzero(ranked >= 0):
            if detached_wing(options[i], guide, g):
                ranked[i] = -1.0
    if ranked.max() >= 0:
        i = int(ranked.argmax())
        return i, "confirmed" if ranked[i] > 1 else "hip" if hip[i] else "paired"
    # The eave check is restricted to same-frame pre-review measurements.
    # The independently trained scorer ranks competing supported options.
    for i in np.argsort(-scores, kind="stable"):
        if restore_eave(outline, options[i], guide, g):
            return int(i), "detector"
    return None, "keep"
