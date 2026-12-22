"""Retain independent optical valley alternatives around an existing valley before duplicate suppression."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import vicmap_valley_conflicts as model
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from . import vicmap_valley_conflict_data as data
from .fieldwork_native_fold_check import OUT as FIELD


@lru_cache(maxsize=1)
def signature():
    return (
        old.sha(Path(__file__))
        + old.sha(FIELD / "vector-weights.npz")
        + old.sha(Path(model.__file__))
    )


def near(path, choices, g):
    if not len(choices):
        return []
    p = np.asarray(path)
    v = p[1] - p[0]
    length = np.linalg.norm(v)
    if length < 1e-8:
        return []
    u = v / length
    direction = choices[:, 1] - choices[:, 0]
    size = np.linalg.norm(direction, axis=1)
    along = (choices - p[0]) @ u * g
    lateral = np.abs((choices - p[0]) @ (u[::-1] * [-1, 1])) * g
    share = (np.minimum(along.max(1), length * g) - np.maximum(along.min(1), 0.0)) / np.maximum(
        1.0e-7, np.minimum(size, length) * g
    )
    return np.flatnonzero(
        (size * g >= 1.5)
        & (np.abs(direction @ u) / np.maximum(size, 1.0e-8) > 0.94)
        & (lateral.mean(1) <= 0.67)
        & (share >= 0.45)
    )


def candidates(k, r, control):
    cache_file = data.WORK / "alternates" / (r["id"] + ".json")
    raw = first.WORK / "vectors/junction-predict" / (r["id"] + ".npz")
    if not raw.is_file():
        first.make_maps([(k, sources.survey_row(r))])
        first.materialize(("junction-predict", k, sources.survey_row(r)))
    with np.load(raw, allow_pickle=False) as arr:
        if (
            len(arr["truth"])
            or len(arr["paths"]) != int(arr["count"])
            or str(arr["chip"]) != control["chip"]
            or str(arr["id"]) != r["id"]
        ):
            raise ValueError("Supervised rows or wrong pixels in preselection")
        key = corpus.digest(
            (
                signature() + str(arr["sig"]) + json.dumps(control["previous"], sort_keys=True)
            ).encode()
        )
        if cache_file.exists():
            stored = json.loads(cache_file.read_bytes())
            if stored["key"] == key:
                return stored["lines"]
        paths = arr["paths"]
        retained = [
            near(model.path(q), paths, control["g"])
            for q in control["previous"]
            if q["kind"] == "valley"
        ]
        valid = np.unique(np.concatenate(retained)).astype(int) if retained else np.array([], int)
        if len(valid):
            probs, ext = first.scores(arr["x"][valid], FIELD / "vector-weights.npz")
            likelihood = probs[:, model.KINDS.index("valley") + 1]
            merit = likelihood * (0.42 + 0.58 * np.clip(ext, 0.0, 1.0))
            scored = {
                int(i): float(s)
                for i, s, v, top in zip(valid, merit, likelihood, probs[:, 1:].max(1), strict=True)
                if s >= 0.18 and v >= top - 0.16
            }
        else:
            scored = {}
    given = [model.path(q) for q in control["proposals"] if q["kind"] == "valley"]
    added = []
    for ids in retained:
        accepted = 0
        for i in sorted((i for i in ids if i in scored), key=scored.get, reverse=True):
            p = paths[i]
            if any(
                min(np.linalg.norm(p - q, axis=1).max(), np.linalg.norm(p - q[::-1], axis=1).max())
                * control["g"]
                < 0.26
                for q in given
            ):
                continue
            added.append(
                dict(
                    kind="valley",
                    level="reserve",
                    source="native optical alternatives",
                    points=p.round(5).tolist(),
                    score=round(scored[i], 5),
                )
            )
            given.append(p)
            accepted += 1
            if accepted == 7:
                break
    corpus.save(cache_file, dict(key=key, lines=added))
    return added


def materialize(job):
    k, r = job
    raw = data.input_for(k, r)
    return len(candidates(k, r, raw))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    rows = [(k, sources.survey_row(r)) for group in data.enrollment().values() for k, r in group]
    with ProcessPoolExecutor(7) as pool:
        print(
            "Recovered preselection alternatives",
            sum(pool.map(materialize, rows, chunksize=2)),
            flush=True,
        )
