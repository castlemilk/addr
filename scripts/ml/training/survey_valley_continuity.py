"""Check that two independently fitted surfaces meet across a later-flight valley profile."""

import numpy as np
from shapely.geometry import LineString

from . import gable_survey_checks as gables
from . import roof_return_judge as profile


def side_plane(s, d, z, length):
    if len(z) < 10 or np.ptp(s) < 0.56 * length:
        return None
    design = np.column_stack((np.ones(len(s)), s, d))
    coefficients, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    if rank < 3:
        return None
    error = abs(z - design @ coefficients)
    keep = error <= max(0.08, 2.6 * np.median(error))
    if (
        keep.sum() < 9
        or np.count_nonzero(keep & (s < 0)) < 3
        or np.count_nonzero(keep & (s > 0)) < 3
    ):
        return None
    coefficients, _, rank, _ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
    residual = float(np.quantile(abs(z - design @ coefficients), 0.8))
    if rank < 3 or residual > 0.12:
        return None
    return coefficients, residual


def continuous_trough(cloud, p):
    axis, length = gables.geometry.unit(p)
    normal = gables.geometry.perpendicular(axis)
    delta = cloud[:, :2] - p.mean(0)
    s = delta @ axis
    d = delta @ normal
    near = (abs(s) <= 0.44 * length) & (abs(d) <= 1.75)
    s, d, z = s[near], d[near], cloud[near, 2]
    checks = []
    for offset in (0, -0.2, 0.2, -0.4, 0.4):
        sides = []
        for sign in (-1, 1):
            across = d - offset
            select = (across * sign >= 0.20) & (across * sign <= 1.32)
            fit = side_plane(s[select], across[select], z[select], length)
            if fit is None:
                break
            sides.append(fit)
        if len(sides) != 2:
            continue
        (left, le), (right, re) = sides
        if not -1.6 <= left[2] <= -0.09 or not 0.09 <= right[2] <= 1.6:
            continue
        stations = np.array([-0.32, 0.0, 0.32]) * length
        gap = max(abs((left[0] - right[0]) + (left[1] - right[1]) * stations))
        if gap > 0.16:
            continue
        record = dict(
            photoToSurveyOffsetM=offset,
            maxGapM=round(float(gap), 3),
            crossSlopes=[round(float(c[2]), 3) for c in (left, right)],
            residualM=round(max(le, re), 3),
        )
        checks.append((gap + max(le, re), record))
    return min(checks, key=lambda c: c[0])[1] if checks else None


def near_step(p, edge):
    u, length = gables.geometry.unit(p)
    v, _ = gables.geometry.unit(edge)
    return abs(u @ v) >= 0.72 and LineString(p).intersection(
        LineString(edge).buffer(1.2, cap_style="round")
    ).length >= max(0.72, 0.30 * length)


class Judge:
    def __init__(self, cloud, g, joins):
        self.profile = profile.Judge(cloud, g)
        self.cloud = cloud
        self.g = g
        self.edges = [np.asarray(j["edge"]) * g for j in joins]
        self.known = {}

    def verify(self, line):
        p = np.asarray(line) * self.g
        key = min(p.tobytes(), p[::-1].tobytes())
        if key not in self.known:
            proof = continuous_trough(self.cloud, p)
            reason = (
                "continuous_trough" if proof else "two_slopes_do_not_establish_a_continuous_trough"
            )
            for edge in self.edges:
                if not near_step(p, edge):
                    continue
                # A profile straddling two roof ends can form a spurious V in plan.
                # Recheck the line using only samples on its own side of the step.
                normal = gables.geometry.perpendicular(gables.geometry.unit(edge)[0])
                sign = np.sign((p.mean(0) - edge[0]) @ normal)
                keep = sign * ((self.cloud[:, :2] - edge[0]) @ normal) > 0.30
                if (
                    not proof
                    or not keep.any()
                    or profile.Judge(self.cloud[keep], self.g).profile(p) != 3
                ):
                    proof = None
                    reason = "unresolved_beside_a_measured_height_step"
                    break
            self.known[key] = dict(accepted=proof is not None, reason=reason, fit=proof)
        return self.known[key]

    def classify(self, lines):
        labels = self.profile.classify(lines)
        return np.asarray(
            [
                (-1 if v == 3 and not self.verify(p)["accepted"] else v)
                for p, v in zip(lines, labels, strict=True)
            ],
            int,
        )
