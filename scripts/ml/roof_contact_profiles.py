"""Evidence of an attached lower roof. Shared wall and both returns in metres."""

import numpy as np

from . import roof_edge_filters as edge


def features(p, rgb, z, g, q):
    c, h = edge.strips(p, rgb, z, g, q)
    light, ch, white, black = edge.contrast(c)
    # Along the shared span, compare the lower plane on the far side with
    # its continuation under the upper wall. A hollow followed by a climb
    # suggests a gap, even if the two outside corners happen to line up.
    base = np.median(h[3, :, 24:29], axis=1)
    line = h[3, :, 9:28] - base[:, None]
    fall = np.median(line[:, :4], axis=1)
    trough = np.maximum(0, -line[:, 5:].min(1))
    bounce = (line[:, 6:] - np.minimum.accumulate(line[:, 6:], axis=1)).max(1)
    seam = np.argmax(line[:, :-4] - line[:, 4:], axis=1)
    dip = np.minimum(
        np.median(light[3, :, :9], axis=1), np.median(light[3, :, 24:], axis=1)
    ) - light[3, :, 11:22].min(1)
    supported = (fall > 0.6) & (trough < 0.4) & (bounce < 0.62)
    a, b, k, d = np.asarray(q["part"])
    width, depth = np.linalg.norm(d - a) * g, np.linalg.norm(b - a) * g
    x = [
        width,
        depth,
        width * depth,
        min(width, depth),
        width / max(depth, 0.1),
        np.std(seam),
        np.std(fall),
        np.std(base),
        np.mean(fall > 0.6),
        np.mean((dip > 30) & (trough > 0.16)),
        np.mean(supported),
    ]
    # Measure the weakest end as well as the average. Mirroring the building
    # must not change the decision. Absolute wall height is deliberately absent.
    for v in (trough, bounce, dip, abs(seam - 5), supported, black[3, :, 11:22].max(1)):
        ends = [np.mean(v[:6]), np.mean(v[-6:])]
        x.extend([np.median(v), min(ends), max(ends), np.mean(v)])
    # Detect a real termination on the front and two returns. Compare the
    # image gradient to the height gradient in each cross-section.
    inside = np.median(h[:3, :, 7:11], axis=2)
    outside = np.median(h[:3, :, 23:28], axis=2)
    drop = inside - outside
    field = h[:3, :, 8:21] - h[:3, :, 12:25]
    rim = abs(light[:3, :, 9:22] - light[:3, :, 11:24]) / (
        light[:3, :, 9:22] + light[:3, :, 11:24] + 40
    )
    colour = np.linalg.norm(ch[:3, :, 9:22] - ch[:3, :, 11:24], axis=-1)
    optical = rim + colour + 0.5 * white[:3, :, 10:23]
    pos = field.argmax(2)
    agree = (abs(pos - optical.argmax(2)) <= 3) & (field.max(2) > 0.48) & (optical.max(2) > 0.09)
    strong = (drop > 1.10) & (abs(pos - 6) <= 5)
    for v in (
        strong,
        agree,
        (drop > 1.8) & (drop < 4.6),
        np.clip(drop, 0, 4),
        abs(pos - 6),
        field.max(2),
        optical.max(2),
        np.abs(inside - np.median(inside, axis=1)[:, None]),
    ):
        avg = v.mean(1)
        x.extend(
            [avg[0], min(avg[1:]), max(avg[1:]), min(v[1:, :7].mean(1)), min(v[1:, -7:].mean(1))]
        )
    return np.round(x, 5).tolist()
