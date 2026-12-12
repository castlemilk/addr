"""Independent withheld contour-level check, using only frozen Vicmap files.

Drop every segment from a set of entire levels before triangulating. Score at
one midpoint per valid withheld segment. This checks reconstruction of the
historical observations, not the accuracy of present-day ground levels.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import shapely as shp

from .terrain import Contours, pixel, raster, to_lonlat
from .vicmap_elevation import CONTOURS, REGIONS, read


def check(rows, bounds, fold, near=None):
    held, used = [], []
    for row in rows:
        (held if row["properties"]["altitude"] % 5 == fold else used).append(row)
    test = Contours(held)
    # No spot heights or held-out contours may participate in this fit.
    model = raster(Contours(used), bounds)
    xy = shp.get_coordinates(shp.line_interpolate_point(test.lines, 0.5, normalized=True))
    predicted = model.sample(xy)
    keep = np.isfinite(predicted)
    errors = abs(predicted[keep] - test.z[keep])
    result = {
        "fold": fold,
        "withheld": len(held),
        "collapsed": test.discarded,
        "midpoints": len(test.lines),
        "checked": len(errors),
    }
    if not len(errors):
        return result
    largest = np.flatnonzero(keep)[np.argmax(errors)]
    result.update(
        mae=round(float(errors.mean()), 3),
        median=round(float(np.median(errors)), 3),
        p90=round(float(np.percentile(errors, 90)), 3),
        worst=round(float(errors.max()), 3),
        worstAt=to_lonlat([xy[largest]])[0],
    )
    if near is not None:
        point = shp.Point(*pixel(*near))
        index = test.tree.nearest(point)
        nearest = shp.get_point(shp.shortest_line(point, test.lines[index]), -1)
        sample = model.sample(shp.get_coordinates(nearest))[0]
        result["nearest"] = {
            "point": to_lonlat(nearest.coords)[0],
            "level": float(test.z[index]),
            "prediction": round(float(sample), 3) if np.isfinite(sample) else None,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=list(REGIONS), default="mooroolbark")
    parser.add_argument("--fold", choices=range(5), type=int, default=2)
    parser.add_argument("--near", type=float, nargs=2, metavar=("LON", "LAT"))
    args = parser.parse_args()
    layers, _ = read(region=args.region)
    report = check(layers[CONTOURS], REGIONS[args.region], args.fold, args.near)
    print(json.dumps(report, allow_nan=False, indent=2))
