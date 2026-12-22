"""Reserve another Swiss survey sheet and freeze the v41 comparator on its original photos."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import evaluate_roof_crest_repair as previous
from .prepare_parallel_folds import compressed, saved

OUT = Path("docs/mooroolbark-residential/ridge-bends-valleys-v42")
WORK = Path(".run/roof-bend-valleys-v42")
FRESH = "bend-confirmation"
SHEET = "1168-12"
TILES = ("2625-1203", "2626-1203", "2627-1203", "2626-1204")
frames = previous.roster.frames
init = previous.prior.first.old.run.train.dev.init


@contextmanager
def context(panel):
    if panel != FRESH:
        with previous.roster.context(panel) as key:
            yield key
        return
    state = frames.OUT, frames.WORK, frames.TILES
    frames.OUT, frames.WORK, frames.TILES = OUT, WORK, TILES
    try:
        with frames.context(frames.PANEL) as key:
            yield key
    finally:
        frames.OUT, frames.WORK, frames.TILES = state


def reserve():
    for p in OUT.parent.rglob("*source.json"):
        if p.is_relative_to(OUT):
            continue
        data = json.loads(p.read_bytes())
        if set(TILES) & set(data.get("tiles", {})) or SHEET in data.get("buildings", {}).get(
            "url", ""
        ):
            raise ValueError(f"Survey already present in {p}")
    with context(FRESH) as key:
        frames.roster.prior.roster.source.reserve_swiss(
            folder=WORK / key,
            manifest=OUT / "source.json",
            shapes=OUT / "footprints.json.gz",
            tiles=TILES,
            sheet=SHEET,
            per_tile=24,
            seed="ridge-bends-v42",
        )
    ids = [r["id"] for rows in saved(OUT / "footprints.json.gz").values() for r in rows]
    old = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    train = json.loads((previous.prior.OUT / "training.json").read_bytes())
    if (
        not ids
        or len(ids) != len(set(ids))
        or set(ids) & (old | set(train["trainingIds"] + train["validationIds"]))
    ):
        raise ValueError("New buildings overlap an established split")


def baseline(tile):
    # This stage draws from the frozen footprint and RGB. Survey lines and
    # facet heights are read only by the scorer after the paired prediction seal.
    p = WORK / ("baseline-" + tile + ".json.gz")
    m = previous.model
    prev = m.parent
    signed = m.DIGEST(m.CARD)
    if p.exists() and saved(p)["model"] == signed:
        return
    records = []
    with context(FRESH) as key:
        for uid, im, roof, g in frames.roster.frames(key, tile):
            field = prev.plane.field_model.infer(im, roof, g)
            optical = prev.joins.aerial.predict(im, roof, g)
            plane = prev.plane.predict(im, roof, g, field=field)
            roles = prev.parent.parent.parent.classify(
                prev.joins.choose(im, roof, g, optical, plane, field), roof, g, field
            )
            early = prev.parent_drawing(im, roof, g, field, optical, roles)
            v40 = prev.complete(im, roof, g, field, early, optical)
            current = m.complete(im, roof, g, field, v40, early)
            records.append(
                dict(
                    id=uid,
                    g=g,
                    input=previous.prior.first.old.run.batch.fingerprint(im, roof, g),
                    layout=current["jointLayout"],
                    **{
                        v: previous.prior.first.old.compact(gr)
                        for v, gr in (
                            (previous.prior.BASE, early),
                            (previous.BASE, v40),
                            (previous.NEW, current),
                        )
                    },
                )
            )
    compressed(p, dict(model=signed, rows=records))
    print(tile, len(records), "signed v41 aerials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reserve", "baseline"))
    if parser.parse_args().stage == "reserve":
        reserve()
    else:
        with ProcessPoolExecutor(4, initializer=init) as pool:
            list(pool.map(baseline, TILES))
