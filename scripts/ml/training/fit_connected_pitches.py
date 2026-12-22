"""Learn when photo-supported pitched faces outperform the previous aerial graph on survey buildings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import connected_pitch_model as model
from ..scene_training import atomic_json
from . import calibrate_native_valleys as native
from . import connected_pitch_roster as roster
from . import fit_aerial_valleys as dev
from . import valley_span_metrics as spans
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays


def measures(graph, refs, g):
    groups = []
    for k in ("valley", "ridge", "hip"):
        drawn = [q["points"] for q in graph["lines"] if q["kind"] == k]
        p = np.asarray(drawn).reshape(-1, 2, 2) * g
        marks = np.asarray(refs[k]).reshape(-1, 2, 2) * g
        m = spans.measure(marks.tolist(), p.tolist())
        n = len(m["matches"])
        groups.append(np.array([n, len(p) - n, m["coveredM"]]))
    v, r, h = groups
    return np.r_[v, (r + h)[:2]]


def packet(job):
    split, tile, number = job[:3]
    source = dev.path(job)
    train = saved(source)["rows"]
    card = model.previous.registered()
    calibration = (
        {r["id"]: r for r in saved(native.cache(job))["rows"]} if split == "calibration" else {}
    )
    result = []
    for r in train:
        uid, g = r["id"], r["g"]
        polygon = Polygon(r["ring"], r["holes"])
        graph = r["graph"]
        if uid in calibration:
            graph, _ = model.previous.decode(
                polygon, g, graph, *native.args(calibration[uid]), card["policy"]
            )
        refs = {"valley": r["ref"], **r["crests"]}
        with Image.open(dev.PHOTO / (uid + ".png")) as photo:
            candidates = model.options(photo, polygon, g, graph)
        start = measures(graph, refs, g)

        dup = model.duplicate_eave_lines(polygon, g, graph)
        remove = {**graph, "lines": [q for q in graph["lines"] if q["id"] not in dup]}
        result.append(
            dict(
                id=uid,
                simple=r["simple"],
                marks=len(r["ref"]),
                candidates=[
                    dict(x=x.tolist(), y=(measures(q, refs, g) - start).tolist(), variant=tag)
                    for q, x, tag in candidates
                ],
                duplicate=(measures(remove, refs, g) - start).tolist() if dup else [0.0] * 5,
            )
        )
    compressed(file(job), dict(rows=result, input=model.DIGEST(source)))
    print(split, tile, number, len(result), sum(len(r["candidates"]) for r in result), flush=True)


def file(job):
    return roster.WORK / ("fit-" + "-".join(map(str, job[:3])) + ".gz")


def fit():
    tr, ca = [], []
    for job in dev.PARTS():
        packet = saved(file(job))
        if packet["input"] != model.DIGEST(dev.path(job)):
            raise ValueError("Different training packet")
        (ca if job[0] == "calibration" else tr).extend(packet["rows"])
    groups = [[r["id"] for r in rs] for rs in (tr, ca)]
    held = {r["id"] for rs in saved(roster.OUT / "footprints.json.gz").values() for r in rs}
    held.update(r["id"] for r in saved(roster.previous.OUT / "drawings.json.gz"))
    used = json.loads((dev.OUT / "training.json").read_bytes())
    if (
        set(groups[0]) != set(used["trainingIds"])
        or set(groups[1]) != set(used["calibrationIds"])
        or len(set(sum(groups, []))) != sum(map(len, groups))
        or held.intersection(sum(groups, []))
    ):
        raise ValueError("A physical roof crossed the split")
    examples = [q for r in tr for q in r["candidates"]]
    x = np.asarray([q["x"] for q in examples])
    y = np.asarray([q["y"] for q in examples])
    w = [1 / len(r["candidates"]) for r in tr for q in r["candidates"]]
    forest = ExtraTreesRegressor(
        n_estimators=128,
        max_depth=10,
        min_samples_leaf=3,
        max_features=0.80,
        random_state=5061,
        n_jobs=3,
    )
    forest.fit(x, y, sample_weight=w)
    weights = dev.old.prep.arrays(forest)
    np.testing.assert_allclose(
        model.estimates(x[::15], weights), forest.predict(x[::15]), atol=1e-7
    )
    save_arrays(model.WEIGHTS, **weights)
    score = np.full(len(ca), -np.inf)
    delta = np.zeros((len(ca), 5))
    duplicates = np.array([r["duplicate"] for r in ca])
    simple = np.asarray([r["simple"] for r in ca])
    for i, r in enumerate(ca):
        if r["candidates"]:
            pred = model.release_value(model.estimates([q["x"] for q in r["candidates"]], weights))
            j = int(np.argmax(pred))
            score[i], delta[i] = pred[j], r["candidates"][j]["y"]
    best = None
    for cutoff in [999.0, *np.arange(-2, 6.01, 0.25)]:
        take = score >= cutoff
        for resolve in (True, False):
            effects = np.where(take[:, None], delta, duplicates if resolve else 0.0)
            v = effects.sum(0)
            # The simple-roof control must stay clean. Recover missing length without
            # introducing net false valleys on the independent calibration buildings.
            if min(v[0], v[2], v[3]) < -1e-6 or v[1] > 0 or effects[simple, 1].sum() > 0:
                continue
            rank = (float(model.release_value(v)), -int(take.sum()), float(cutoff), resolve)
            if best is None or rank > best[0]:
                best = (
                    rank,
                    dict(minScore=float(cutoff), resolveDuplicate=resolve),
                    v.tolist(),
                    int(take.sum()),
                )
    if best is None:
        raise ValueError("Unreachable unchanged control")
    _, policy, change, selected = best
    atomic_json(
        roster.OUT / "training.json",
        dict(
            trainingIds=groups[0],
            calibrationIds=groups[1],
            code=model.DIGEST(__file__),
            candidateLayouts=len(x),
            candidateRoofs=sum(bool(r["candidates"]) for r in tr),
            trainingValleys=sum(r["marks"] for r in tr),
            calibrationValleys=sum(r["marks"] for r in ca),
            selected=selected,
            calibrationChange=change,
            policy=policy,
            weights=model.DIGEST(model.WEIGHTS),
        ),
    )
    print(
        "Fit",
        len(x),
        "layouts on",
        len(tr),
        "training roofs;",
        len(ca),
        "calibration roofs.",
        policy,
        selected,
        change,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    if parser.parse_args().stage == "prepare":
        with ProcessPoolExecutor(4, initializer=dev.roster.base.data.init) as workers:
            list(workers.map(packet, dev.PARTS()))
    else:
        fit()
