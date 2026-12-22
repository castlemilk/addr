"""Reserve a fresh footprint-selected Christchurch panel before testing ridge completions."""

import argparse
from functools import cache

from .. import roof_crest_spans as baseline
from . import christchurch_roof_returns as raw
from . import reserve_span_roofs as previous
from . import roof_return_judge_data as verification
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved

MANIFEST = previous.MANIFEST.with_name("christchurch-junction-roofs-v23.json")
SHAPES = MANIFEST.with_suffix(".geojson.gz")
EARLY = MANIFEST.with_name("christchurch-junction-returns-v23.json")
LATE = MANIFEST.with_name("christchurch-junction-judge-v23.json")
SIZE = 96


@cache
def roster():
    header = read(MANIFEST)
    rows = saved(SHAPES)
    if (
        header["shapesSha256"] != digest(SHAPES)
        or header["baseline"] != digest(baseline.REGISTRATION)
        or header["previous"] != digest(previous.MANIFEST)
        or header["surveys"] != digest(previous.prior.heights.HEIGHTS)
        or len(rows) != SIZE
        or len({r["id"] for r in rows}) != SIZE
    ):
        raise ValueError("The reserved junction panel changed")
    return header, rows


def reserve():
    if not MANIFEST.exists():
        previous.reserve_panel(
            MANIFEST,
            SHAPES,
            [previous.prior.previous, previous.prior, previous],
            baseline.REGISTRATION,
            SIZE,
            radius=100,
            seed="roof-junctions-v23",
            clear_whole_tiles=False,
        )
    roster()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reserve", "earlier", "later"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "reserve":
        reserve()
    elif args.action == "earlier":
        raw.prepare(
            args.workers,
            roofs={r["id"]: r["bounds"] for r in roster()[1]},
            register=EARLY,
            reservation=MANIFEST,
        )
    else:
        verification.prepare(args.workers, rows=roster()[1], register=LATE, reservation=MANIFEST)
