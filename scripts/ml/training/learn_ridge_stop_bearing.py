"""Learn the permissible terminal bearing change from separate surveyed roofs in native RGB."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import ridge_stop_bearing as bearing
from . import learn_ridge_stop_choice as fit

core, d, old = fit.model, fit.data, fit.old
# Select an operating range from sub-tolerance corrections measured in ground
# metres and a lateral-to-longitudinal change. Keep equal evidence on the old ray.
rules = [(t, r) for t in (0.35, 0.50, 0.70, 0.90) for r in (0.25, 0.38, 0.52, 0.75)]


def extract(job):
    split, row, b, marks = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    f = core.parent.Frame(im, roof, g)
    rng = np.random.default_rng(old.trials.seed("ordered-stop/" + split + "/" + row["id"]))
    out = np.zeros((len(rules), 5))
    for lines, slot, group, truth, side, mode in fit.example_paths(f, b, marks, rng):
        if truth is None:
            continue
        z = core.evidence(f, lines, slot, side, group)
        if z is None:
            continue
        edge = np.flatnonzero(z.eave & (z.kinds == core.STRUCTURAL_EAVE))
        if not len(edge):
            continue
        j = int(edge[0])
        target = truth[int(np.argmax(truth @ z.outward))]
        anchor = core.parent.geom.base.path(lines[slot])[1 - side] * g
        u = core.parent.unit(truth[1] - truth[0])
        n = core.parent.geom.normal(u)
        for k, rule in enumerate(rules):
            v = bearing.along_ray(z, j, g, rule)
            pt = z.points[v]
            err = np.linalg.norm(pt - target)
            over = (pt - target) @ z.outward
            # Preserve the previously observed span as well as its endpoint.
            curve = anchor + np.linspace(0.05, 0.95, 12)[:, None] * (pt - anchor)
            offsets = abs((curve - truth[0]) @ n)
            cost = (
                np.linalg.norm(pt - target)
                + 2 * np.mean(np.maximum(0, offsets - 0.23))
                + 1.5 * max(0, over - 0.42)
            )
            weight = 1.0 if mode == "native" else 0.45
            out[k] += weight * np.array(
                [cost, float(err <= 0.50), float(over > 0.50), offsets.mean(), 1.0]
            )
    return out


def main():
    panels = {}
    for group in ("train", "dev"):
        with ProcessPoolExecutor(6) as workers:
            panels[group] = np.stack(
                list(workers.map(extract, fit.training_jobs(group), chunksize=3))
            ).sum(0)

    def score(v):
        return (-v[:, 0] + 0.8 * v[:, 1] - 0.75 * v[:, 2]) / v[:, 4]

    means = score(panels["train"]) + 0.4 * score(panels["dev"])
    # Under near-equal fit use the more stable existing ray for small corrections.
    eligible = np.flatnonzero(means >= means.max() - 0.003)
    k = max(eligible, key=lambda i: (rules[i][0], -rules[i][1]))
    sha = core.parent.whole.sha
    old.corpus.save(
        bearing.OUT / "bearing.json",
        dict(
            rule=rules[k],
            parent=sha(bearing.OUT / "owner-choice.json"),
            program=sha(Path(__file__)),
            engine=sha(Path(bearing.__file__)),
            settings=rules,
            training=panels["train"].tolist(),
            development=panels["dev"].tolist(),
        ),
    )
    print(rules[k], means.max(), panels["train"][k].tolist(), flush=True)


if __name__ == "__main__":
    main()
