"""Photographic support for a provisional crest inside an unresolved main roof."""

import numpy as np

from .roof_flat_square import line_appearance


def descriptors(views, points, g):
    all_views = []
    for r in views:
        paths = (points - r.origin) * r.scale
        length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
        unit = (paths[:, 1] - paths[:, 0]) / np.maximum(1e-9, length[:, None])
        n = unit[:, ::-1] * [-1, 1]
        core = line_appearance(r, paths)
        outside = line_appearance(
            r, np.concatenate([paths + n[:, None] * 1.15 / r.g, paths - n[:, None] * 1.15 / r.g])
        )
        left, right = np.split(outside, 2)
        distances = r.sample(r.distance, paths, [-0.75, 0, 0.75], 15)
        centre = distances[:, :, 1]
        lo = distances.min(axis=2)
        all_views.append(
            np.column_stack(
                [
                    core,
                    core[:, :10] - 0.5 * (left[:, :10] + right[:, :10]),
                    r.fold_features(paths),
                    r.alignment(paths),
                    np.mean(lo > 0.6, axis=1),
                    np.quantile(centre, 0.25, axis=1),
                    np.max(centre, axis=1),
                    length / np.sqrt(r.roof.area),
                ]
            )
        )
    data = np.stack(all_views)
    return np.column_stack([data.mean(0), np.ptp(data, axis=0)]).astype(np.float32)


def open_layout(graph, faces):
    return (
        not graph.get("apexes")
        and len(graph.get("roofFaces", [])) == len(faces)
        and graph.get("faceAudit", {}).get("status") == "needs review"
    )


def typed(x, lines):
    kinds = np.asarray([q["kind"] for q in lines])
    return np.column_stack([x, *[(kinds == k) for k in ("ridge", "hip", "valley")]]).astype(
        np.float32
    )
