"""Compose adjacent-wing training examples from measured, unmodified source-aerial sections."""

import numpy as np

from .. import roof_stepped_ridges as m
from ..experiments.roof_benchmark.reviews import line_match_pairs


def source_sections(frame, refs, rng, classifier):
    gt = (np.asarray(refs["ridge"]) * frame.g).tolist()
    sources = []
    for length, mid, u, width, _ in m.wings.eave_pairs(frame.roof, frame.g):
        if not 5.0 <= length * frame.g <= 27 or not 3.3 <= width * frame.g <= 21:
            continue
        axis = m.extent_on_roof(frame.roof, mid, u, np.array([-length, length]) / 2, frame.g)
        if axis is None:
            continue
        observed = m.observe(frame, [m.Wing((), u, width * frame.g, axis)])
        if not observed:
            continue
        w = observed[0]
        labels = {}
        for mode, line in (("gable", w.axis), ("seam", w.seam)):
            hit = bool(line_match_pairs(gt, [(line * frame.g).tolist()]))
            if hit or classifier is None:
                labels[mode] = hit
                continue
            code = int(classifier([line])[0])
            near = any(
                m.span_in(np.asarray(axis), line) > 0.45 * m.unit(line)[1]
                and abs(m.unit(np.asarray(axis))[0] @ m.unit(line)[0]) > 0.95
                and abs(m.offsets(np.asarray(axis), line, frame.g)).mean() < 1.7
                for axis in refs["ridge"]
            )
            labels[mode] = None if code < 0 else (code == 1 and not near)
        if all(value is None for value in labels.values()):
            continue
        sources.append((w, labels))
        if len(sources) == 3:
            break
    if len(sources) > 1:
        rng.shuffle(sources)
    return sources


def reposition(w, origin, scale):
    u, _ = m.unit(w.axis)
    basis = np.stack((u, m.transverse(u)), axis=1)

    def transform(line):
        p = (line - w.axis[0]) @ basis
        p[:, 0] *= scale
        return p + origin

    return m.Observation(
        transform(w.axis),
        transform(w.seam),
        w.width,
        w.span,
        w.contrast,
        w.polarity,
        w.offset,
        w.drift,
    )


def examples(sections, g, rng, hypothetical):
    # Only along-wing affine placements change. Optical measurements and survey
    # match labels belong to the original, disjoint train/validation source roofs.
    for i, (first, label) in enumerate(sections):
        others = [(first, label)]
        if len(sections) > 1:
            others.append(sections[(i + 1) % len(sections)])
        for second, other_label in others:
            n = 2 + int(rng.random() < 0.35)
            group = []
            x = 0.0
            step = rng.uniform(0.65, min(2.5, 0.32 * min(first.width, second.width))) / g
            for j in range(n):
                w = first if not j % 2 else second
                p = reposition(w, np.array([x, j % 2 * step]), rng.uniform(0.83, 1.18))
                group.append(p)
                x = p.axis[1, 0] + rng.uniform(-0.9, 0.4) / g
            for graph in hypothetical(group, rng, g):
                for a in m.candidates(group, graph, g):
                    if label[a.method] is None or other_label[a.method] is None:
                        continue
                    yield (
                        a.features.tolist(),
                        int(label[a.method] and other_label[a.method]),
                        "composed",
                    )


def measured_examples(frame, refs, rng, hypothetical, classifier):
    return list(examples(source_sections(frame, refs, rng, classifier), frame.g, rng, hypothetical))
