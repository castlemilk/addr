"""Collect registered training photos, older drawings and independent survey lines by building."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import bend_valley_roster as roster
from . import fit_roof_crest_repair as last
from .prepare_parallel_folds import compressed, saved

WORK, OUT, previous = roster.WORK, roster.OUT, roster.previous
model = previous.model


def path(job):
    a, t, i, _ = job
    return WORK / f"development-{a}-{t}-{i}.json.gz"


def photo_bounds(roof, g):
    lo = np.floor(np.asarray(roof.bounds[:2]) - 3 / g - 3).astype(int)
    hi = np.ceil(np.asarray(roof.bounds[2:]) + 3 / g + 3).astype(int)
    return list(map(int, (*lo, *hi)))


def prepare(job):
    a, t, _, ids = job
    signature = [model.DIGEST(model.CARD), *last.graph_inputs(job)]
    target = path(job)
    if target.is_file() and saved(target)["signature"] == signature:
        return
    old = {r["id"]: r for r in saved(last.last.data.cache_path(job))["rows"]}
    src = {r["id"]: r for r in saved(last.last.last.initial.batch_file(job))["rows"]}
    compact = previous.prior.first.old.compact
    rows = []
    (WORK / "training-photos").mkdir(parents=True, exist_ok=True)
    for uid, im, roof, g, shift, tri in last.last.data.fit.layout.development_roofs(a, t, set(ids)):
        r = old[uid]
        original = previous.prior.first.old.run.batch.fingerprint(im, roof, g)
        if original != r["input"]:
            raise ValueError("Changed development source")
        field = model.parent.plane.field_model.infer(im, roof, g)
        base, earlier = last.base_graph(r, src[uid], im, roof, g, field)
        v41 = model.complete(im, roof, g, field, base, earlier)
        bounds = photo_bounds(roof, g)
        photo = WORK / "training-photos" / (uid + ".png")
        im.crop(bounds).save(photo)
        refs = previous.prior.first.fit.labels.swiss_lines(tri, g, shift)
        rows.append(
            dict(
                id=uid,
                input=original,
                image=model.DIGEST(photo),
                origin=bounds[:2],
                g=g,
                layout=v41["jointLayout"],
                ref=refs,
                early=compact(earlier),
                base=compact(base),
                current=compact(v41),
            )
        )
    if set(ids) != {r["id"] for r in rows}:
        raise ValueError("Missing fitting building")
    compressed(target, dict(signature=signature, rows=rows))
    print(a, t, job[2], len(rows), flush=True)


def batches():
    return last.last.data.fit.batches()


def split():
    groups = {"train": [], "calibration": []}
    for job in batches():
        b = saved(path(job))
        if b["signature"] != [model.DIGEST(model.CARD), *last.graph_inputs(job)]:
            raise ValueError("Out-of-date development drawings")
        groups["calibration" if job[0] == "calibration" else "train"].extend(b["rows"])
    sets = {k: {r["id"] for r in rows} for k, rows in groups.items()}
    historic = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    new = {r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile}
    expected = json.loads((previous.prior.OUT / "training.json").read_bytes())
    if (
        any(len(sets[k]) != len(rows) for k, rows in groups.items())
        or sets["train"] & sets["calibration"]
        or (sets["train"] | sets["calibration"]) & (historic | new)
        or sets["train"] != set(expected["trainingIds"])
        or sets["calibration"] != set(expected["validationIds"])
    ):
        raise ValueError("Fitting, calibration or evaluation roster mismatch")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=9)
    with ProcessPoolExecutor(parser.parse_args().workers, initializer=roster.init) as p:
        list(p.map(prepare, batches()))
