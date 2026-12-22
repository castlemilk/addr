"""Continue an existing ridge across a foliage-clipped eave using the adjacent exposed roof edge."""

import cv2
import numpy as np
from shapely.affinity import scale
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

from .vicmap_fold_rescue import axes, path


def distances_on_ray(origin, direction, boundary, limit):
    ray = LineString([origin, origin + limit * direction])
    hit = boundary.intersection(ray)
    out = []
    for part in getattr(hit, "geoms", [hit]):
        if part.is_empty:
            continue
        if part.geom_type not in ("LineString", "Point"):
            continue
        out.extend((np.asarray(part.coords) - origin) @ direction)
    return sorted(float(d) for d in out if d >= -1e-6)


def sample(field, pts):
    x, y = np.moveaxis(np.asarray(pts), -1, 0)
    return cv2.remap(
        field,
        x.astype("float32").reshape(1, -1),
        y.astype("float32").reshape(1, -1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(x.shape)


class Frame:
    def __init__(self, image, roof, g):
        self.g = g
        self.roof = scale(roof, xfact=g, yfact=g, origin=(0, 0))
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        self.size = np.array(rgb.shape[1::-1])
        self.light = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 0.7)
        red, green, blue = np.moveaxis(rgb, 2, 0)
        leaf = (green > red * 1.055 + 0.012) & (green > blue * 1.055 + 0.013)
        # Isolated coloured map pixels or a single tile have little weight.
        leaf &= cv2.boxFilter(leaf.astype("float32"), -1, (3, 3)) >= 0.34
        self.foliage = leaf.astype("float32")
        self.distance = cv2.distanceTransform((~leaf).astype("uint8"), cv2.DIST_L2, 5) * g
        smooth = orient(self.roof.simplify(max(0.16, 1.45 * g), preserve_topology=True), sign=1)
        rim = np.array(smooth.exterior.coords)[:-1]
        self.edges = np.stack([rim, np.roll(rim, -1, axis=0)], axis=1)
        self.lengths, self.axes = axes(self.edges)
        self.outward = self.axes[:, ::-1] * [1, -1]

    def profile(self, coords, u):
        n = u[::-1] * [-1, 1]
        values = []
        for width in (0.26, 0.65):
            mid = sample(self.light, coords / self.g)
            left = sample(self.light, (coords - n * width) / self.g)
            right = sample(self.light, (coords + n * width) / self.g)
            jump, cap = left - right, mid - 0.5 * (left + right)
            values += [
                abs(jump.mean()),
                np.abs(jump).mean(),
                abs(np.sign(jump).mean()),
                abs(cap.mean()),
                np.abs(cap).mean(),
                abs(np.sign(cap).mean()),
            ]
        return np.array(values)

    def face_agreement(self, origin, u, distance, length):
        """Signed face contrast must persist on exposed pixels beyond the old stop."""
        normal = u[::-1] * [-1, 1]
        before = origin + np.linspace(-min(0.55 * length, 3.2), -0.15, 19)[:, None] * u
        after = origin + np.linspace(0.12 * distance, 0.91 * distance, 19)[:, None] * u
        evidence = []
        for width in (0.30, 0.65):
            samples = []
            peaks = []
            for pos in (before, after):
                a, b = pos - normal * width, pos + normal * width
                exposed = (sample(self.foliage, a / self.g) < 0.5) & (
                    sample(self.foliage, b / self.g) < 0.5
                )
                jump = sample(self.light, a / self.g) - sample(self.light, b / self.g)
                offset = np.column_stack(
                    [
                        sample(self.light, (a + normal * t) / self.g)
                        - sample(self.light, (b + normal * t) / self.g)
                        for t in (-1.05, 1.05)
                    ]
                )
                if exposed.sum() >= 5:
                    samples.append(jump[exposed])
                    peaks.append(np.median(np.abs(jump[exposed]) - np.abs(offset[exposed]).mean(1)))
                else:
                    samples.append(np.array([0.0]))
                    peaks.append(0.0)
            left, right = samples
            sign = np.sign(np.median(left))
            common = max(0.0, min(abs(np.median(left)), np.median(right) * sign))
            agree = min((sign * left > 0.012).mean(), (sign * right > 0.012).mean())
            evidence.extend([common, agree, min(peaks), min(len(left), len(right)) / 19])
        return np.array(evidence)

    def proposals(self, lines, index, end):
        b = lines[index]
        if b["kind"] != "ridge":
            return []
        p = path(b) * self.g
        o = p[end]
        length = np.linalg.norm(o - p[1 - end])
        if length < 2.8 or self.roof.boundary.distance(Point(o)) > 1.65:
            return []
        u = (o - p[1 - end]) / length
        limit = min(6.0, 0.60 * length)
        exits = distances_on_ray(o, u, self.roof.exterior, limit)
        if not exits or exits[0] > 1.70 or not self.roof.buffer(0.09).covers(Point(o)):
            return []
        exit_at = max(0.0, exits[0])
        junction = 0
        ahead = limit
        for i, fold in enumerate(lines):
            if i == index:
                continue
            q = path(fold) * self.g
            size, d = axes(q[None])
            if size[0] < 0.25:
                continue
            seg = LineString(q)
            tipdist = np.linalg.norm(q - o, axis=1).min()
            aligned = abs(u @ d[0])
            if seg.distance(Point(o)) <= 0.23 and aligned < 0.94:
                # An existing transverse T or a fan of hips is a physical stopping point.
                if tipdist >= 0.42:
                    return []
                junction += int(tipdist <= 0.30)
            stations = (q - o) @ u
            lateral = abs((q - o) @ (u[::-1] * [-1, 1]))
            if (
                aligned > 0.96
                and lateral.max() < 0.48
                and stations.min() < limit
                and stations.max() > 0.45
            ):
                return []
            for s in distances_on_ray(o, u, seg, limit):
                if s > 0.23:
                    ahead = min(ahead, s)
        if junction >= 2:
            return []
        for hole in self.roof.interiors:
            forward = distances_on_ray(o, u, hole, limit)
            if forward:
                ahead = min(ahead, max(0.0, forward[0] - 0.12))
        area_end = o + exit_at * u
        h = sample(self.distance, np.array([o, area_end]) / self.g).min()
        if h > 3.25:
            return []
        delta = self.edges[:, 0] - o
        denominator = u @ self.outward.T
        station = np.divide(
            (delta * self.outward).sum(1),
            denominator,
            out=np.full(len(delta), -1.0),
            where=denominator > 0.02,
        )
        xy = o + station[:, None] * u
        e_along = ((xy - self.edges[:, 0]) * self.axes).sum(1)
        extra = np.maximum.reduce([-e_along, e_along - self.lengths, np.zeros(len(e_along))])
        # The landing must extrapolate a real, adjacent, outward-facing eave past the clip.
        eligible = (
            (denominator > 0.79)
            & (self.lengths >= 1.45)
            & (station > max(0.42, exit_at + 0.20))
            & (station <= min(limit, ahead + 0.06))
            & (extra >= 0.04)
            & (extra <= np.minimum(6.5, 1.55 * self.lengths + 0.30))
        )
        back = self.profile(o + np.linspace(-min(4.0, 0.60 * length), -0.08, 17)[:, None] * u, u)
        output = []
        for j in np.flatnonzero(eligible):
            dist = float(station[j])
            tip = xy[j]
            if len(exits) > 1 and any(exit_at + 0.15 < t < dist - 0.10 for t in exits):
                continue
            if (tip / self.g < 2).any() or (tip / self.g > self.size - 3).any():
                continue
            pos = o + np.linspace(0.04, dist, 17)[:, None] * u
            f = sample(self.foliage, pos / self.g)
            leaf = sample(self.distance, pos / self.g)
            # The neighbourhood may hold the canopy while the latest aerial reveals the seam.
            if leaf.min() > 2.15:
                continue
            front = self.profile(pos, u)
            exterior = self.profile(tip + np.linspace(0.20, 1.10, 9)[:, None] * u, u)
            nearend = 0 if e_along[j] < 0 else 1
            exposed = self.edges[j, nearend]
            along_eave = exposed + np.linspace(0, 1, 17)[:, None] * (tip - exposed)
            contrast = sample(self.light, (along_eave - 0.3 * self.outward[j]) / self.g) - sample(
                self.light, (along_eave + 0.3 * self.outward[j]) / self.g
            )
            agreement = self.face_agreement(o, u, dist, length)
            normal = u[::-1] * [-1, 1]
            crown = np.stack(
                [
                    sample(self.foliage, (pos + offset * normal) / self.g)
                    for offset in (-0.65, -0.30, 0.0, 0.30, 0.65)
                ]
            )
            canopy_share = float((crown.max(axis=0) > 0.5).mean())
            x = np.r_[
                length,
                self.g,
                dist,
                exit_at,
                dist - exit_at,
                denominator[j],
                extra[j],
                self.lengths[j],
                extra[j] / self.lengths[j],
                h,
                leaf.min(),
                leaf.mean(),
                f.mean(),
                junction,
                abs(contrast.mean()),
                np.abs(contrast).mean(),
                abs(np.sign(contrast).mean()),
                back,
                front,
                exterior,
                np.abs(front - back),
                front - exterior,
                canopy_share,
                agreement,
            ]
            output.append(
                dict(
                    end=end,
                    distanceM=dist,
                    beyondOutlineM=dist - exit_at,
                    oldTip=(o / self.g).tolist(),
                    tip=(tip / self.g).tolist(),
                    eave=self.edges[j].tolist(),
                    inferredEavePixels=(np.stack([exposed, tip]) / self.g).tolist(),
                    nearFoliageM=float(leaf.min()),
                    incidentEnds=junction,
                    faceContrast=float(agreement[0]),
                    consistentFaceFraction=float(agreement[1]),
                    canopyAlongExtension=canopy_share,
                    x=x,
                )
            )
        return output


def draw(frame, lines, predict, threshold, limit=2):
    result = list(lines)
    moves = []
    # Accepted changes are immediately visible when examining neighbouring folds.
    for i, line in enumerate(lines):
        if line["kind"] != "ridge":
            continue
        for end in (0, 1):
            candidates = frame.proposals(result, i, end)
            if not candidates:
                continue
            probabilities = predict(np.array([q["x"] for q in candidates]))
            j = int(np.argmax(probabilities))
            if probabilities[j] < threshold or len(moves) >= limit:
                continue
            best = candidates[j]
            p = path(result[i]).copy()
            p[end] = best["tip"]
            inferred = [
                *result[i].get("inferredEnds", []),
                dict(
                    end=end,
                    previousTip=best["oldTip"],
                    eave=best["inferredEavePixels"],
                    basis="straight ridge and adjacent exposed eave",
                    status="inferred",
                ),
            ]
            result[i] = dict(result[i], points=p.round(6).tolist(), inferredEnds=inferred)
            moves.append(
                dict(
                    slot=i,
                    score=float(probabilities[j]),
                    **{k: v for k, v in best.items() if k not in ("x", "eave")},
                )
            )
    return result, moves
