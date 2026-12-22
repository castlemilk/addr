"""Compare a narrow roof projection with the roof immediately across its join."""

import cv2
import numpy as np


def features(reader, corners):
    a, b, c, d = (corners - reader.origin) * reader.scale
    u = np.linspace(0.15, 0.85, 13)[:, None]
    join = a + u * (d - a)
    direction = b + u * (c - b) - join
    depth = np.linalg.norm(direction, axis=1, keepdims=True)
    unit = direction / depth
    width = np.linalg.norm(d - a) * reader.g

    def pixels(image, xy):
        return cv2.remap(
            image, xy.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype(float)

    depths = np.linspace(0.2, 0.78, 8)[None, :, None]
    inside = join[:, None] + direction[:, None] * depths
    host = join[:, None] - unit[:, None] * np.minimum(depth, 1.65 / reader.g)[:, None] * depths
    roof_side = pixels(reader.distance, host)
    if (roof_side > 0.12).mean() < 0.85:
        return None
    panel, main = (pixels(reader.rgb, xy) for xy in (inside, host))
    x = [width, float(depth.mean()) * reader.g, width / (depth.mean() * reader.g)]
    for section in (panel, main):
        tone = section.mean(axis=2)
        x.extend(np.percentile(tone, [15, 50, 85]))
        x.extend(np.median(np.abs(section - np.median(section, axis=(0, 1))), axis=(0, 1)))
        x.extend(
            (
                np.median(section[:, :, 1] - section[:, :, 0]),
                np.median(section[:, :, 2] - section[:, :, 0]),
                np.mean(np.max(section, axis=2) - np.min(section, axis=2) < 18),
            )
        )
    differences = np.median(panel, axis=1) - np.median(main, axis=1)
    x.extend(np.median(differences, axis=0))
    x.extend(np.percentile(np.linalg.norm(differences, axis=1), [20, 50, 80]))
    paths = np.array([[a, d], [b, c], [a, b], [c, d]])
    profiles = reader.profiles(paths)
    x.extend(profiles[0])
    x.extend(profiles[1:].mean(axis=0))
    return np.asarray(x)
