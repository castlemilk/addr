"""Measure endpoint agreement only on the development blocks used to fit wing candidates."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import collect_wing_axes as samples
from .prepare_parallel_folds import compressed, saved


def folder():
    return samples.WORK / (
        "endpoint-labels-" + samples.digest(__file__)[:12] + "-" + samples.folder().name
    )


def quality(kind, truth, record, g):
    if kind == "apex":
        return []
    targets = np.asarray(truth, dtype=float)
    values = []
    for opts, indices in zip(record["candidates"], record["matches"], strict=True):
        if not indices:
            values.append(0.0)
            continue
        p = np.asarray(opts["points"]) * g
        t = targets[indices] * g
        u = p[1] - p[0]
        norm = np.linalg.norm(u)
        projection = (t - p[0]) @ (u / max(norm, 1e-8))
        overlap = np.maximum(
            0, np.minimum(norm, projection.max(1)) - np.maximum(0, projection.min(1))
        )
        lengths = np.linalg.norm(t[:, 1] - t[:, 0], axis=1)
        # Reward both full reference coverage and ending at the correct junction.
        f = 2 * overlap / (norm + lengths + 1e-8)
        values.append(round(float(f.max()), 4))
    return values


def collect(args):
    split, job, part = args
    name = f"{split}-{job[0]}-{job[1]}-{part}.json.gz"
    output = folder() / name
    if output.exists():
        return
    rows = {r["id"]: r for r in saved(samples.folder() / name)}
    output_rows = {}
    for uid, _, _, g, truth, _ in samples.development(job, split, part):
        output_rows[uid] = {
            k: quality(k, truth[k], rec, g) for k, rec in rows[uid]["data"].items() if k != "apex"
        }
    if set(output_rows) != set(rows):
        raise ValueError("Endpoint training examples have a different roof identity")
    compressed(output, output_rows)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers", type=int, default=8)
    a = arg.parse_args()
    with ProcessPoolExecutor(a.workers, initializer=samples.init) as ex:
        list(ex.map(collect, [*samples.jobs("validation"), *samples.jobs("train")]))
