"""Locate a small gable's shared valley head and two outlets on its photographed side eaves."""

import numpy as np

from .measured_valley_branches import sample


def side_eave(roof, root, tip, ridge, g):
    """Intersect the arm with a parallel side eave of the projecting gable."""
    ray = (tip - root) * g
    length = np.linalg.norm(ray)
    direction = ray / length
    rim = np.array(roof.simplify(0.12 / g, preserve_topology=True).exterior.coords)
    choices = []
    for a, b in zip(rim[:-1], rim[1:], strict=True):
        edge = (b - a) * g
        size = np.linalg.norm(edge)
        if size < 2.4 or abs(edge @ ridge) < 0.98 * size:
            continue
        axis = edge / size
        axes = np.column_stack([direction, -axis])
        if abs(np.linalg.det(axes)) < 0.4:
            continue
        travel, along = np.linalg.solve(axes, (a - root) * g)
        outside = max(0.0, -along, along - size)
        if (
            travel < 2.5
            or abs(travel - length) > min(2.6, 0.33 * length)
            or outside > min(3.4, 0.66 * size)
        ):
            continue
        # Prefer a directly observed eave to a distant extrapolation of a similar edge.
        choices.append((outside + 0.35 * abs(travel - length), a, axis, size, along))
    return min(choices, key=lambda x: x[0])[1:] if choices else None


def evidence(profile, roots, tips):
    """Evaluate whole candidate rays at native pixels and across the independent height grid."""
    distance = np.linalg.norm(tips - roots, axis=-1, keepdims=True)
    unit = (tips - roots) / distance
    normal = unit[..., ::-1] * [-1, 1]
    # Exclude the horizontal gutters and the central three-way junction from the vote.
    length = float(np.median(distance) * profile.g)
    frac = np.linspace(0.13, 0.88, max(9, round(length / max(0.27, profile.g))))
    xy = roots[..., None, :] + frac[:, None] * (tips - roots)[..., None, :]
    normal = normal[..., None, :]

    def samples(grid, origin, px_per_m, scale, radius):
        centre = (xy - origin) * scale
        across = radius * px_per_m * normal
        return sample(grid, centre - across), sample(grid, centre + across)

    def optical(radius):
        left, right = samples(profile.photo, profile.origin, 1 / profile.g, 1, radius)
        return right - left

    narrow = optical(max(0.18, 0.84 * profile.g))
    broad = optical(max(0.42, 1.8 * profile.g))
    light = np.sign(np.median(broad, axis=-1, keepdims=True))
    contrast = np.mean(np.clip(light * (0.7 * narrow + 0.3 * broad), -0.18, 0.30), axis=-1)
    if profile.height is None:
        return contrast, None
    centre = sample(profile.height, (xy - profile.ref) * profile.g / profile.cell)
    left, right = samples(
        profile.height, profile.ref, 1 / profile.cell, profile.g / profile.cell, 0.85
    )
    curvature = (left + right - 2 * centre) / 0.85
    terrain = np.mean(np.clip(curvature, -0.25, 0.95), axis=-1)
    return contrast, terrain


def outlets(profile, roof, root, tips, ridge_end):
    """Keep the established three-plane junction fixed. Check both side eaves independently."""
    if profile.height is None:
        return {}
    g = profile.g
    ridge = ridge_end - root
    ridge /= np.linalg.norm(ridge)
    eaves = [side_eave(roof, root, tip, ridge, g) for tip in tips]
    if any(e is None for e in eaves):
        return {}
    changes = {}
    for i, (tip, (a, axis, size, station)) in enumerate(zip(tips, eaves, strict=True)):
        crossing = a + station * axis / g
        old_length = np.linalg.norm(tip - root) * g
        excess = old_length - np.linalg.norm(crossing - root) * g
        if excess < max(0.65, 2 * g):
            continue
        offsets = station + np.arange(-1.5, 1.501, 0.15)
        margin = min(2.7, 0.52 * size)
        offsets = offsets[(offsets >= -margin) & (offsets <= size + margin)]
        if not len(offsets):
            continue
        targets = a + offsets[:, None] * axis / g
        optical, height = evidence(profile, root, targets)
        merit = optical + 0.17 * height - 0.012 * abs(offsets - station)
        j = int(merit.argmax())
        new_tip = targets[j]
        old_light, old_height = evidence(profile, root, tip)
        if (
            optical[j] >= 0.035
            and height[j] >= 0.22
            and optical[j] + 0.17 * height[j] >= old_light + 0.17 * old_height - 0.01
            and np.linalg.norm(new_tip - tip) * g <= 2.5
            and np.linalg.norm(new_tip - root) * g < old_length - 0.4
        ):
            changes[i] = new_tip
    return changes
