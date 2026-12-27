"""Writes the mock district's overlay tiles: buildings, trees, water, parks and roads, for the 3D map.

Called by 32-map.mjs as `python -m scripts.mock.data.map_tiles <shapes.json> <out.mbtiles>`. A shape is
{"layer", "type": "polygon" | "line", "points": [[lon, lat], ...], "from": first zoom, "props": {...}}.
"""

import json
import sys

import mapbox_vector_tile

from scripts.ml.tiles import (
    TILE_EXTENT,
    MBTilesWriter,
    iter_tiles,
    lonlat_to_tile_local,
    vector_layers_json,
)

ZOOMS = range(8, 17)


def main(source: str, out: str) -> None:
    with open(source) as file:
        given = json.load(file)
    tiles: dict[tuple[int, int, int], dict[str, list[dict]]] = {}
    for shape in given["shapes"]:
        points = shape["points"]
        lons, lats = [p[0] for p in points], [p[1] for p in points]
        box = (min(lons), min(lats), max(lons), max(lats))
        for z in ZOOMS:
            if z < shape["from"]:
                continue
            # A shape on the edge of a tile goes whole into each tile it touches. The map draws one of them.
            for x, y in iter_tiles(box, z):
                local = [tuple(round(v) for v in lonlat_to_tile_local(lon, lat, x, y, z)) for lon, lat in points]
                if len(set(local)) < (3 if shape["type"] == "polygon" else 2):
                    continue  # Too small to see at this zoom.
                geometry = {"type": "Polygon", "coordinates": [local]} if shape["type"] == "polygon" else {"type": "LineString", "coordinates": local}
                tiles.setdefault((z, x, y), {}).setdefault(shape["layer"], []).append({"geometry": geometry, "properties": shape["props"]})
    names = sorted({shape["layer"] for shape in given["shapes"]})
    with MBTilesWriter(out) as writer:
        writer.set_metadata({
            "name": "Mock district", "description": "Made-up buildings, trees and roads", "format": "pbf", "type": "overlay", "version": "2",
            "minzoom": ZOOMS[0], "maxzoom": ZOOMS[-1], "bounds": ",".join(f"{v:.6f}" for v in given["bounds"]), "attribution": "Mock source, made up",
            "json": vector_layers_json({name: {"minzoom": ZOOMS[0], "maxzoom": ZOOMS[-1], "fields": {}} for name in names}),
        })
        for (z, x, y), layers in tiles.items():
            data = mapbox_vector_tile.encode(
                [{"name": name, "features": features} for name, features in layers.items()],
                default_options={"y_coord_down": True, "extents": TILE_EXTENT},
            )
            writer.write_tile(z, x, y, data)
        print(f"{writer.tile_count} tiles")


if __name__ == "__main__":
    main(*sys.argv[1:])
