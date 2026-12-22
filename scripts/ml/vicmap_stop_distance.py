"""Regress physical endpoint displacement from competing native stops along an observed crease."""

import numpy as np

from . import vicmap_ridge_stops as station


def describe(frame, paths, kinds, station_weights):
    p = np.asarray(paths, float).reshape(-1, 2, 2)
    if len(p) > 24:
        groups = [
            describe(frame, p[i : i + 24], kinds[i : i + 24], station_weights)
            for i in range(0, len(p), 24)
        ]
        return np.vstack(groups)
    u = station.units(p)
    length = np.linalg.norm(p[:, 1] - p[:, 0], axis=1) * frame.g
    profiles, eave = station.scan(frame, p, kinds, station_weights)
    geometry = station.sample(frame.eave, p)
    cols = [np.asarray(kinds), length, np.minimum(frame.g, 0.5) * np.ones(len(p)), *geometry.T]
    cols.extend(profiles.T)
    cols.extend((profiles - profiles[:, station.ZERO : station.ZERO + 1]).T[::2])
    cols.extend(eave[:, ::3].T)
    for scale in (3.0, 8.0, 16.0):
        # Average credible stations. This avoids a large jump when two similar tile edges compete.
        logp = scale * profiles - 0.5 * (station.STATIONS / 1.5) ** 2
        logp[(eave < -0.15) | (length[:, None] + station.STATIONS < 1.0)] -= 16
        mass = np.exp(logp - logp.max(1)[:, None])
        mass /= mass.sum(1)[:, None]
        mean = mass @ station.STATIONS
        cols.extend(
            [
                mean,
                np.sqrt(np.sum(mass * (station.STATIONS[None] - mean[:, None]) ** 2, axis=1)),
                mass[:, : station.ZERO].sum(1),
            ]
        )
    for inward in (0.0, -0.9, 0.9):
        local = frame.features(p[:, 1] + inward * u / frame.g, u, kinds)
        cols.extend(
            local[:, [1, 2, 3, 4, 5, 16, 17, 18, 29, 30, 31, 42, 43, 44, -6, -5, -4, -3, -2, -1]].T
        )
    return np.column_stack(cols).astype("float32")


def estimates(frame, paths, kinds, first, second):
    x = describe(frame, paths, kinds, first)
    return np.clip(station.endpoint_score(second, x), -2.8, 2.0)


def apply(frame, lines, choices, corrections, option):
    """Use all existing topology checks for a learned signed displacement."""
    if len(choices) != len(corrections):
        raise ValueError("One predicted distance per free end is required")
    after = list(lines)
    edits = []
    plans = []
    for (n, j, _, _), distance in zip(choices, corrections, strict=True):
        source = lines[n].get("source")
        if option["scope"] == "junction" and source != "native junction termination":
            continue
        if option["scope"] == "ridges" and lines[n]["kind"] != "ridge":
            continue
        if option["trimOnly"] and distance > 0:
            continue
        if abs(distance) >= option["margin"]:
            plans.append((abs(distance), n, j, distance * option["scale"]))
    for _, n, j, shift in sorted(plans, reverse=True):
        p = np.asarray(after[n]["points"], float)
        original = np.asarray(lines[n]["points"])
        u = original[j] - original[1 - j]
        length = np.linalg.norm(u) * frame.g
        new = p[j] + shift * u / np.linalg.norm(u) / frame.g
        if np.linalg.norm(new - p[1 - j]) * frame.g < max(1.1, length * 0.48):
            continue
        others = np.array(
            [[q["points"][0], q["points"][-1]] for i, q in enumerate(after) if i != n]
        ).reshape(-1, 2, 2)
        if not station.safe_move(frame, p[[1 - j, j]], new, others):
            continue
        p[j] = new
        after[n] = dict(after[n], points=p.round(5).tolist())
        edits.append(
            dict(line=n, end=j, shiftM=round(float(shift), 5), source="learned endpoint distance")
        )
    return after, edits
