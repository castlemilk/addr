"""Apply the review canopy checkpoint to an original aerial and upstream model ridge drawing."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .training import check_canopy_wing as wide
from .training import select_canopy_endpoint as endpoints


def update_ridges(image, outline, metres_per_pixel, lines):
    if not np.isfinite(metres_per_pixel) or metres_per_pixel <= 0:
        raise ValueError("metresPerPixel must be positive and finite")
    if outline.geom_type != "Polygon" or outline.is_empty or not outline.is_valid:
        raise ValueError("Expected a single valid roof polygon in native image pixels")
    return endpoints.draw(image, outline, metres_per_pixel, lines, check=wide.native)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "image", type=Path, help="Original aerial in the same pixel frame as the drawing"
    )
    p.add_argument(
        "geometry",
        type=Path,
        help="JSON with eave.ring, optional eave.holes, metresPerPixel and lines",
    )
    args = p.parse_args()
    packet = json.loads(args.geometry.read_bytes())
    eave = packet["eave"]
    with Image.open(args.image) as photo:
        lines, changes = update_ridges(
            photo,
            Polygon(eave["ring"], eave.get("holes", [])),
            float(packet["metresPerPixel"]),
            packet["lines"],
        )
    print(json.dumps(dict(lines=lines, inferredEnds=changes), allow_nan=False))


if __name__ == "__main__":
    main()
