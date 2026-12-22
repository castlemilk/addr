"""Resolve local inputs read-only. Run from the repository with python3 -m scripts.ml.roof_storage."""

import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BULK = Path("/Volumes/gamma-systems-1")
ROOTS = (
    BULK / "addr-tiles",
    BULK / "addr" / "addr-tiles",
    Path("/Volumes/gamma-systems-2/addr-tiles"),
)
INPUTS = (
    "data/scenes",
    "data/training",
    "data/reviews",
    "data/vicmap",
    "data/roof-network",
    "data/roof-surface-images",
    "scripts/ml/training/vendor",
    "scripts/ml/models/sam3-hf",
    ".run/eave-choice",
    ".run/eave-junctions",
    ".run/terrace-routing",
    ".run/roof-redraw",
    ".run/roof-model-loop",
)


def tiles(provider="vicmap", *, required=False, roots=ROOTS):
    """Explicit provider settings take precedence, even when the drive is offline."""
    setting = os.getenv("ADDR_" + provider.upper() + "_TILE_ARCHIVE")
    dirs = [Path(setting).expanduser()] if setting else [root / provider for root in roots]
    for directory in dirs:
        db = directory / "tiles.db"
        if db.is_file() and os.access(db, os.R_OK) and db.stat().st_size > 0:
            return directory
    if required:
        raise FileNotFoundError(
            "No readable " + provider + " tiles.db under " + ", ".join(map(str, dirs))
        )
    return dirs[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", action="append", choices=INPUTS, default=[])
    parser.add_argument(
        "--tile-root",
        action="store_true",
        help="Print only the archive containing vicmap/tiles.db",
    )
    args = parser.parse_args(argv)
    missing = []
    for name in INPUTS:
        path = REPO / name
        ok = path.is_dir() and os.access(path, os.R_OK | os.X_OK)
        if name in args.require and not ok:
            missing.append(name)
        if not args.tile_root:
            print(name, "→", path.resolve(), "" if ok else "(unavailable)")
    if missing:
        parser.error("Missing required inputs " + ", ".join(missing))
    try:
        path = tiles(required=True)
        if args.tile_root:
            if path.name != "vicmap":
                parser.error("Expected a vicmap directory for the multi-provider root")
            print(path.parent)
        else:
            print("Optional tile archive →", path)
    except FileNotFoundError as error:
        if args.tile_root:
            parser.error(str(error))
        print("Optional raw tiles unavailable. Use verified local captures.")


if __name__ == "__main__":
    main()
