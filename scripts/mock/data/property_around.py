"""What lies around the made-up homes: parcels, reserves, survey marks, service areas and drains."""

import hashlib
import shutil
from pathlib import Path

import numpy as np
import shapely as shp
from pyproj import Transformer

from scripts.ml import (
    city_stormwater,
    service_areas,
    vicmap_position,
    vicmap_streets,
    vicmap_surroundings,
)
from scripts.ml.rainfall import encode, write_file

from .property import CREDIT, EXTRAS, HOMES, ROOT, at, box_ring, dice, polygon, save, stamp
from .property_captures import layout
from .property_ground import collection, height
from .property_registers import roads

TO_MGA = Transformer.from_crs(4326, 7855, always_xy=True)


def grid(points):
    return [[round(v, 3) for v in TO_MGA.transform(*p)] for p in points]


def rows(layer, shapes, kind):
    """Shapes on the metric grid the neighbourhood importer asks for."""
    out = []
    for i, (points, props) in enumerate(shapes):
        line = grid(points)
        coordinates = line if kind == "LineString" else [line] if kind == "Polygon" else [[line]]
        out.append(
            {
                "type": "Feature",
                "id": f"{layer}.{i}",
                "geometry": {"type": kind, "coordinates": coordinates},
                "properties": {"ufi": 73000001 + i, "pfi": 73500001 + i, **props},
            }
        )
    return collection(out, {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::7855"}})


def surroundings():
    folder = vicmap_surroundings.ROOT / "mooroolbark"
    shutil.rmtree(folder, ignore_errors=True)
    lots = {h["lotSpot"]: h["lot"] for h in HOMES if h["lot"]}
    parcels = [(ring, {"status": "A", "z_level": "G"}) for ring in lots.values()]
    parcels += [
        (e["ring"], {"status": "A", "z_level": "S" if e["kind"] == "townhouse" else "G"})
        for e in EXTRAS
        if e["ring"]
    ]
    parcels.append((box_ring(-160, 36, 40, 60), {"status": "P", "z_level": "G"}))
    casements, lines = roads()

    def about(p):
        return {k: p[k] for k in ("road_status", "feature_type_code", "ezi_road_name_label")}

    for layer, shapes, kind in (
        ("parcel_view", parcels, "MultiPolygon"),
        (
            "road_casement_polygon",
            [(f["geometry"]["coordinates"][0], {"z_level": "G"}) for f in casements],
            "Polygon",
        ),
        (
            "tr_road",
            [(f["geometry"]["coordinates"], about(f["properties"])) for f in lines],
            "LineString",
        ),
    ):
        save(folder / "source" / f"{layer}-0.json", rows(layer, shapes, kind))
    vicmap_surroundings.build(
        False, folder / "source", folder / "nearby.json", district=vicmap_surroundings.DISTRICT
    )


def services():
    """Two electricity areas meet between two homes. Four kinds of water corporation overlap."""
    folder, (_, wide) = service_areas.CACHE, (None, box_ring(-60000, -60000, 120000, 120000))
    middle = 54.0
    west, east = (
        box_ring(-60000, -60000, 60000 + middle, 120000),
        box_ring(middle, -60000, 60000 - middle, 120000),
    )

    def far(i):
        return box_ring(80000 + 3000 * i, 0, 2000, 2000)

    names = [
        "Mock Power West",
        "Mock Power East",
        "Mock Power Hills",
        "Mock Power Coast",
        "Mock Power and Light With a Rather Long Name",
    ]
    service_areas.DISTRIBUTORS = {n.upper(): n for n in names}
    power = [
        {
            "type": "Feature",
            "id": f"power.{i}",
            "geometry": polygon((west, east, far(1), far(2), far(3))[i]),
            "properties": {"pfi": 74000001 + i, "energy_distributor": n.upper()},
        }
        for i, n in enumerate(names)
    ]
    kinds = service_areas.WATER_TYPES
    water = [
        ("Mock Valley Water", 3, wide),
        ("Mock Region Drainage", 4, wide),
        ("Mock Rural Water", 2, box_ring(-60000, 100, 120000, 60000)),
        ("Mock Town Water", 1, far(5)),
    ]
    save(folder / (service_areas.POWER + ".json"), collection(power))
    save(
        folder / (service_areas.WATER + ".json"),
        collection(
            [
                {
                    "type": "Feature",
                    "id": f"water.{i}",
                    "geometry": polygon(ring),
                    "properties": {
                        "watercorp_id": 74500001 + i,
                        "watercorp_name": name,
                        "watercorp_type_id": kind,
                        "watercorp_type": kinds[kind],
                    },
                }
                for i, (name, kind, ring) in enumerate(water)
            ]
        ),
    )
    service_areas.build()


def marks():
    """Survey marks: adjusted, levelled and estimated heights, some below the ground, some with gaps in the record."""
    roll, out = dice("survey marks"), []
    for i, (x, y) in enumerate(
        [
            (-118, -372),
            (12, -373),
            (117, -190),
            (-119, -98),
            (3, -5),
            (118, 87),
            (-117, 179),
            (60, 272),
            (150, -14),
            (-40, 88),
            (30, 180),
            (90, -280),
        ]
    ):
        lon, lat = at(x, y)
        east, north = TO_MGA.transform(lon, lat)
        symbol = ("ASCT", "SCT", "SST")[i % 3]
        full = i % 4 != 3
        out.append(
            {
                "type": "Feature",
                "id": f"smes_full.{i}",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "ufi": 75000001 + i,
                    "mark_id": 5000001 + i,
                    "nine_figure_no": f"{900000001 + i}",
                    "name": f"MOCK MARK {i + 1}"
                    + (" WITH A VERY LONG NAME ON ITS PLATE" if i == 4 else ""),
                    "status": "OK",
                    "scn_gda": "YES",
                    "gda2020_technique": "ADJUSTED",
                    "gda2020_uncertainty": "0.02",
                    "gda2020_published_date": "2021-05-03Z",
                    "mga2020_zone": 55,
                    "mga2020_easting": f"{east:.3f}",
                    "mga2020_northing": f"{north:.3f}",
                    "symbol": symbol,
                    "adj_ahd": "YES" if symbol == "ASCT" else "NO",
                    "ahd_height": f"{height(x, y) + roll.normal(0, 0.15):.3f}",
                    "ahd_technique": ("LEVELLING", "DIFFERENTIAL LEVELLING", "GNSS")[i % 3],
                    **(
                        {
                            "v_order": str(3 + i % 3),
                            "ahd_source": "MOCK",
                            "ahd_published_date": "2020-02-14Z",
                            "v_uncertainty": "0.03",
                            "ground_to_mark_offset_m": f"{(-0.2, 0, 0.35)[i % 3]}",
                        }
                        if full
                        else {}
                    ),
                },
            }
        )
    save(vicmap_position.CACHE / "smes_full-0.json", collection(out))
    vicmap_position.build()


def drains():
    """Pits and pipes as the city council would list them, for the homes in the first street only. addr has this layer
    for one real council, so the reader names that council. The records are ours."""
    pits, pipes = [], []
    for i, x in enumerate(range(-110, 111, 22)):
        pits.append(
            (
                {
                    "asset_number": 1001 + i,
                    "object_type_lupvalue": ("Side entry pit", "Junction pit", None)[i % 3],
                    "asset_description": "MOCK PIT",
                    "construction_material_lupvalue": "Concrete" if i % 2 else None,
                },
                shp.Point(at(x, -371.5)),
            )
        )
        if i:
            pipes.append(
                (
                    {
                        "carrying": "Stormwater",
                        "ref": 0 if i == 4 else 2001 + i,
                        "material": "Mock pipe",
                        "diameter": 300 + 75 * (i % 3),
                        "upstr_pit": 1000 + i,
                        "dnstr_pit": 9999 if i == 6 else 1001 + i,
                    },
                    shp.LineString([at(x - 22, -371.5), at(x - (6 if i == 7 else 0), -371.5)]),
                )
            )
    area = shp.MultiPolygon([shp.Polygon(box_ring(-126, -379, 252, 93))])
    raw = {name: hashlib.sha256(name.encode()).hexdigest() for name in city_stormwater.SHAPES}
    sources = {
        name: {
            "layer": name,
            "title": CREDIT,
            "records": n,
            "licence": city_stormwater.LICENCE,
            "url": f"https://data.melbourne.vic.gov.au/explore/dataset/{name}/",
            "download": city_stormwater.CATALOG + name + "/exports/geojson",
            "retrieved": stamp(7),
            "processed": stamp(20),
            "sha256": raw[name],
            "metadataSha256": raw[name],
        }
        for name, n in (
            (city_stormwater.PITS, len(pits)),
            (city_stormwater.PIPES, len(pipes)),
            (city_stormwater.BOUNDARY, 1),
        )
    }

    def split(items):
        return ([p for p, _ in items], np.array([g for _, g in items]))

    datasets = {
        city_stormwater.PITS: (sources[city_stormwater.PITS], *split(pits)),
        city_stormwater.PIPES: (sources[city_stormwater.PIPES], *split(pipes)),
        city_stormwater.BOUNDARY: (
            sources[city_stormwater.BOUNDARY],
            [{"name": "City of Melbourne"}],
            np.array([area]),
        ),
    }
    data = city_stormwater.prepare(datasets, sorted({tuple(h["point"]) for h in HOMES}))
    data["sources"] = [sources[k] for k in city_stormwater.SHAPES]
    raw = encode(data)
    write_file(Path(ROOT / city_stormwater.OUTPUT), raw)
    write_file(
        Path(ROOT / city_stormwater.OUTPUT).with_suffix(".sha256"),
        hashlib.sha256(raw).hexdigest().encode(),
    )


def build():
    layout()
    vicmap_streets.CREDIT = CREDIT
    surroundings()
    services()
    marks()
    drains()
