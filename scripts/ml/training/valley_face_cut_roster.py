"""Reserve a new Swiss survey sheet and make image-only inputs for the valley cut trial."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

from . import evaluate_roof_crease_roles as last
from . import valley_face_cut_data as data
from .prepare_parallel_folds import compressed, saved

OUT, WORK = data.OUT, data.WORK
SHEET = "1168-13"
TILES = ("2620-1201", "2621-1201", "2622-1201")
PANEL = "new-survey"
roster = last.parent.roster


@contextmanager
def context(area):
    if area != PANEL:
        with last.parent.inputs(area) as key:
            yield key
        return
    config = dict(
        OUT=OUT,
        WORK=WORK,
        TILES=TILES,
        MANIFEST=OUT / "source.json",
        SHAPES=OUT / "footprints.json.gz",
        HEIGHTS=OUT / "heights.json",
    )
    keep = {k: getattr(roster, k) for k in config}
    try:
        for k, v in config.items():
            setattr(roster, k, v)
        yield roster.FRESH
    finally:
        for k, v in keep.items():
            setattr(roster, k, v)


def reserve():
    with context(PANEL) as area:
        for path in OUT.parent.rglob("*.json"):
            if path.is_relative_to(OUT) or not (
                path.name.endswith("source.json") or path.name == "bern.json"
            ):
                continue
            m = json.loads(path.read_bytes())
            if set(TILES) & set(m.get("tiles", {})) or SHEET in m.get("buildings", {}).get(
                "url", ""
            ):
                raise ValueError(f"Survey already used in {path}")
        roster.prior.roster.source.reserve_swiss(
            folder=WORK / area,
            manifest=roster.MANIFEST,
            shapes=roster.SHAPES,
            tiles=TILES,
            sheet=SHEET,
            per_tile=35,
            seed="valley-face-cuts-v39",
        )
        ids = [r["id"] for tile in saved(roster.SHAPES).values() for r in tile]
    past = {r["id"] for r in saved(last.OUT / "drawings.json.gz")}
    train = json.loads((last.parent.OUT / "training.json").read_bytes())
    if (
        not ids
        or len(ids) != len(set(ids))
        or set(ids) & (past | set(train["trainIds"] + train["validationIds"]))
    ):
        raise ValueError("Reused physical building in new evaluation")
    print("Reserved", len(ids), "unseen buildings on", SHEET, flush=True)


def parents(t):
    rows = []
    with context(PANEL) as area:
        for uid, im, roof, g in roster.frames(area, t):
            sig = last.parent.earlier.old.run.batch.fingerprint(im, roof, g)
            prev = last.model.joined.aerial.predict(im, roof, g)
            field = last.model.joined.plane.field_model.infer(im, roof, g)
            graph = data.prior_drawing(im, roof, g, prev, field)
            rows.append(
                dict(
                    id=uid,
                    input=sig,
                    g=g,
                    previous=last.parent.earlier.old.compact(prev),
                    graph={
                        k: graph[k]
                        for k in (
                            "lines",
                            "apexes",
                            "roofFaces",
                            "visibleSeams",
                            "faceAudit",
                            "source",
                        )
                    },
                )
            )
    compressed(
        WORK / f"new-parents-{t}.json.gz",
        dict(checkpoint=last.model.DIGEST(last.model.CARD), rows=rows),
    )
    print("Drew parent models", t, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "parents"))
    args = p.parse_args()
    if args.stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(
            3, initializer=data.fit.layout.first.old.run.train.dev.init
        ) as pool:
            list(pool.map(parents, TILES))
