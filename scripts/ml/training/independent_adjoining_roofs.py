"""Draw each adjoining roof in its own native window before matching either side of a chimney."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import ridge_gable_stop as earlier
from . import crest_context_evaluation as context

data = context.data
old, OUT, WORK = data.old, data.OUT, data.WORK


def detect(job):
    r, role = job
    cv2.setNumThreads(1)
    uid, error = data.data.prior.prepare_native((role, r))
    if error:
        return dict(id=uid, lines=[], error=error)
    raw = data.data.roofs.baseline(r)
    b = data.data.previous((role, r, data.data.prior.replay((role, r, raw))))
    im, poly, g = old.fit.field.photo_roof(role, r)
    lines = earlier.refine(im, poly, g, b["upstream"], (b["lines"], b["edits"], b["mapping"]))[0]
    return dict(
        id=uid,
        lines=[
            dict(kind=q["kind"], points=q["points"], score=q.get("score", 0.5))
            for q in lines
            if q["kind"] == "ridge"
        ],
    )


def collect():
    contexts = list(old.corpus.records(OUT / "fresh-context.jsonl"))
    tiles = {}
    for r in contexts:
        tiles.setdefault(r["tile"], set()).update(r["neighbours"])
    focus = old.read(WORK / "chimney-frame.json")["row"]
    tiles.setdefault(focus["spatialGroup"], set()).update(
        q["id"] for q in old.read(OUT / "chimney-input.json")["adjoiningRoofs"]
    )
    all_rows = []
    for tile, wanted in tiles.items():
        group = data.data.native.source.survey(tile)
        subset = data.data.native.native_windows(
            [tile],
            set(group) - wanted,
            set(),
            WORK / "independent-photos",
            "adjoining-roof-single-view/",
            len(wanted),
        )
        for r in subset:
            original = context.model.footprint(r["eave"])
            if original is None:
                continue
            r["eave"] = context.shifted(original, np.zeros(2))
            if data.data.old.roofs.sources.viable(r):
                all_rows.append(r)
    # A building can have another historical crop. Give this independent view
    # a content-keyed cache identity while retaining the registered property ID.
    jobs = [
        (
            data.data.roofs.ROLE,
            dict(
                data.data.roofs.clean(r), id="adjacent-" + r["id"] + "-" + r["image"]["sha256"][:12]
            ),
        )
        for r in all_rows
    ]
    data.old.roofs.source.vectors.make_maps(jobs)
    with ProcessPoolExecutor(5) as pool:
        drawings = list(pool.map(detect, [(r, role) for role, r in jobs], chunksize=2))
    for d, r in zip(drawings, all_rows, strict=True):
        d["id"] = r["id"]
        d.update(chip=r["image"]["sha256"], window=r["window"], tile=r["spatialGroup"])
    old.corpus.jsonl(OUT / "independent-adjoining-drawings.jsonl", drawings)
    print(
        "Independent roof windows",
        len(drawings),
        "errors",
        sum("error" in r for r in drawings),
        flush=True,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
