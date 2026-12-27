"""Rain, creek levels, wind and summer heat for the made-up suburb, in the archives addr's readers check."""

import datetime as dt
import hashlib
import shutil

from scripts.ml import rainfall as rain
from scripts.ml import station_wind, streamflow, urban_heat, vicmap_hydro
from scripts.ml.vicmap_streets import BOUNDS

from .property import (
    CENTRE,
    CREDIT,
    HOMES,
    NOW,
    ROOT,
    at,
    box_ring,
    dice,
    metres,
    polygon,
    save,
    stamp,
    text,
)
from .property_ground import collection, wavy

# The storm screen opens this gauge and these days by name, so they exist here with invented readings.
GAUGES = {
    "229249A": ("Mock Creek · Sample Bridge", -300, 900),
    "999002A": ("Mock Creek · Placeholder Weir", 2600, -1500),
    "999003A": ("Lorem Creek · Upper", -3900, 2800),
    "999004A": (
        "Lorem Creek · A Gauge With a Very Long Name Beside the Old Footbridge",
        5200,
        4300,
    ),
}
STORMS = {"2022-10-26": 58.4, "2024-01-08": 71.2, "2024-04-02": 34.6, "2011-02-05": 96.8}
LAST = (NOW - dt.timedelta(days=3)).date()


def sources(names):
    files = {}
    for key, url in rain.source_files(stations=GAUGES, series_names=names):
        files[key] = {
            "url": url,
            "sha256": hashlib.sha256(("mock " + key).encode()).hexdigest(),
            "generated": stamp(1),
        }
    return files


def gauges():
    """Every status a day can have: checked, missing, held for quality, incomplete, not adding up, and out of line."""
    rainy, flows = [], []
    wet = {}
    weather = dice("rain")
    for first, last in rain.years():
        day = first
        while day <= last:
            season = 0.32 if day.month in (6, 7, 8, 9, 10) else 0.2
            wet[day] = STORMS.get(day.isoformat()) or (
                round(float(weather.gamma(0.8, 7)), 1) if weather.random() < season else 0.0
            )
            day += rain.DAY
    for g, (key, (name, x, y)) in enumerate(GAUGES.items()):
        roll = dice("gauge " + key)
        lon, lat = at(x, y)
        days, flow = {}, {}
        level = 0.31 + 0.05 * g
        for n, (day, base) in enumerate(wet.items()):
            amounts = [0.0] * 24
            if base:
                share = roll.dirichlet([0.35] * 24) * base * roll.uniform(0.85, 1.15)
                amounts = [round(round(float(v) * 5) / 5, 1) for v in share]
            total = round(sum(amounts), 1)
            odd = n % 61 if day.isoformat() not in STORMS else 0
            readings = [(h, v, 10) for h, v in enumerate(amounts)]
            result = (total, 10)
            if odd == 11 + g:
                result = (None, None)
            elif odd == 23 + g:
                result = (total, 140)
            elif odd == 31:
                readings = readings[:9] + [(9, None, 255)]
            elif odd == 43:
                result = (round(total + 1.2, 1), 10)
            elif day.isoformat() == "2011-02-05" and g == 3:
                readings, result = [(h, 0.2 if h == 4 else 0.0, 10) for h in range(24)], (0.2, 10)
            samples, omitted = [], 0
            for h, mm in enumerate(amounts):
                level = 0.3 + 0.05 * g + (level - 0.3 - 0.05 * g) * 0.82 + mm * 0.045
                if odd == 37 and 6 <= h <= 14:
                    samples.append(None)
                    omitted += 1
                else:
                    samples.append([h * 3600 + int(roll.integers(1, 3600)), round(level, 3), 4])
            days[day.isoformat()] = {
                **rain.rain_day(result, readings),
                "levels": samples,
                "omitted": omitted,
            }
            hours = []
            for h in range(24):
                value = round(0.12 + 1.9 * max(0, (samples[h] or [0, 0.3])[1] - 0.3) ** 1.6, 3)
                hours.append(
                    streamflow.compare(
                        (None, None) if odd == 37 and h == 9 else (value, 10),
                        None if odd == 47 and h > 18 else value,
                    )
                )
            good = [h["meanM3s"] for h in hours if h["status"] == "checked"]
            mean = round(sum(good) / 24, 3) if len(good) == 24 else None
            flow[day.isoformat()] = {
                **streamflow.compare((mean, 10), mean),
                "checkedHours": len(good),
                "hours": hours,
            }
        about = {
            "id": key,
            "name": name,
            "sourceName": "MOCK " + name.upper(),
            "lat": lat,
            "lon": lon,
        }
        rainy.append({**about, "days": days})
        if g != 2:  # This gauge has no flow record.
            flows.append({**about, "days": flow})
    rain.check_neighbours(rainy)
    rain.write_archive(ROOT / rain.OUTPUT, rainy, sources(rain.RAIN_SERIES))
    rain.write_archive(ROOT / streamflow.OUTPUT, flows, sources(rain.FLOW_SERIES))


def wind():
    station_wind.GAUGE_PERIODS = (("2011-02-01", "2011-02-28"), ("2020-01-01", LAST.isoformat()))
    periods, times = station_wind.gauge_calendar()
    stations = []
    for i, (name, x, y, high) in enumerate(
        (
            ("Mock Hill", 3300, -9200, 498.0),
            ("Sample Flat", -4900, -8900, 84.0),
            ("Placeholder Range", -18800, 5400, 61.5),
        )
    ):
        roll, (lon, lat) = dice("wind " + name), at(x, y)
        turn, quality, strength, warm = (roll.random(len(times)) for _ in range(4))
        hours = []
        for n, time in enumerate(times):
            local = time.astimezone(station_wind.LOCAL)
            if quality[n] < 0.015 or (local.year == 2011 and time.hour % 3):
                hours.append(None)
                continue
            season = 7.5 * -((local.month - 7) ** 2 - 18) / -18
            air = int(
                10
                * (
                    15
                    + 1.2 * season
                    + 5 * (1 - abs(local.hour - 15) / 8)
                    + 14 * (warm[n] - 0.5)
                    - high / 160
                )
            )
            if quality[n] < 0.03:
                hours.append([None, None, air])
            elif strength[n] < 0.07:
                hours.append([None, 0, air])
            else:
                centre = 330 if turn[n] < 0.5 else 200 if turn[n] < 0.85 else 90
                hours.append(
                    [
                        int(centre + 70 * (warm[n] - 0.5)) % 360,
                        max(1, int(10 * (1.2 + 9 * strength[n] ** 2))),
                        air if quality[n] > 0.06 else None,
                    ]
                )
        code = f"9990000{i + 1}999"[:11]
        stations.append(
            {
                "id": code,
                "sourceName": "MOCK " + name.upper(),
                "name": name,
                "lat": lat,
                "lon": lon,
                "elevationM": high,
                "history": [],
                "location": {
                    "bureauId": f"99900{i + 1}",
                    "compiled": stamp(60)[:10],
                    "url": f"https://mock.invalid/station-{i + 1}",
                    "csvLat": lat,
                    "csvLon": lon,
                    "csvElevationM": high,
                    "inferred": False,
                    "note": CREDIT,
                },
                "sources": [
                    {
                        "year": year,
                        "url": f"https://mock.invalid/{year}/{code}.csv",
                        "sha256": hashlib.sha256(f"{year}{code}".encode()).hexdigest(),
                    }
                    for year in sorted({t.year for t in times})
                ],
                "hours": hours,
            }
        )
    raw = rain.encode(
        {
            "schema": 2,
            "timeZone": station_wind.LOCAL.key,
            "periods": periods,
            "first": "2020-01-01",
            "last": "2024-12-31",
            "calendar": [int(t.astimezone(station_wind.LOCAL).strftime("%Y%m%d%H")) for t in times],
            "stations": stations,
        }
    )
    rain.write_file(ROOT / station_wind.OUTPUT, raw)
    rain.write_file(
        (ROOT / station_wind.OUTPUT).with_suffix(".sha256"),
        (hashlib.sha256(raw).hexdigest() + "\n").encode(),
    )


def heat():
    """Small blocks around each half street, hotter with less shade. The far north-east has none."""
    roll = dice("heat")
    west, east = -126, 126
    shapes = [(west, -700, 126, 330), (0, -700, 126, 330)]
    for row in range(8):
        south = (row - 4) * 92
        for x, w in ((west, 126), (0, 63), (63, 63)):
            if not (row == 7 and x == 63):
                shapes.append((x, south - 2, w, 92))
    shapes.append((east, -60, 200, 200))
    # Neighbours have to share every corner, so all of them stand on one grid of lines.
    xs = sorted({v for x, _, w, _ in shapes for v in (x, x + w)})
    ys = sorted({v for _, y, _, h in shapes for v in (y, y + h)})

    def outline(x, y, w, h):
        across, up = [v for v in xs if x <= v <= x + w], [v for v in ys if y <= v <= y + h]
        path = (
            [(v, y) for v in across]
            + [(x + w, v) for v in up[1:]]
            + [(v, y + h) for v in reversed(across[:-1])]
            + [(x, v) for v in reversed(up[:-1])]
        )
        return [at(*p) for p in path]

    def reading(i, code, shade):
        small, medium, large = (round(shade * v, 2) for v in (0.5, 0.3, 0.2))
        grass, shrub = round(float(roll.uniform(8, 22)), 2), round(float(roll.uniform(2, 9)), 2)
        trees = small + medium + large
        return {
            "OBJECTID": i,
            "UHI18_M": round(float(12 - 0.22 * (trees + grass) + roll.normal(0, 0.6)), 2),
            "PERANYVEG": trees + grass + shrub,
            "PERANYTREE": trees,
            "PERGRASS": grass,
            "PERSHRUB": shrub,
            "PERTR03_10": small,
            "PERTR10_15": medium,
            "PERTR15PL": large,
            **code,
        }

    folder = urban_heat.CACHE
    shutil.rmtree(ROOT / folder, ignore_errors=True)
    suburb = [box_ring(-3000, -3000, 9000, 9000)]
    for layer, rings, code in (
        (urban_heat.BLOCKS, [outline(*s) for s in shapes], lambda i: {"MB_CODE16": f"999{i:08d}"}),
        (urban_heat.SUBURBS, suburb, lambda i: {"LOCALITY": "MOOROOLBARK"}),
    ):
        rows = [
            {
                "type": "Feature",
                "id": i + 1,
                "geometry": polygon(ring),
                "properties": reading(i + 1, code(i + 1), float(roll.uniform(2, 40))),
            }
            for i, ring in enumerate(rings)
        ]
        save(
            folder / f"{layer}.ids.json",
            {"objectIdFieldName": "OBJECTID", "objectIds": [r["id"] for r in rows]},
        )
        save(folder / f"{layer}.geojson", {"type": "FeatureCollection", "features": rows})
    urban_heat.build()


def hydro():
    """A creek, a drain, a wetland, a pond and the structures on them, some of them inside a lot."""

    def line(pts):
        return {"type": "LineString", "coordinates": [at(*p) for p in pts]}

    def dot(x, y):
        return {"type": "Point", "coordinates": at(x, y)}

    creek = [(-420 + 40 * i, -185 + 12 * ((i * 7) % 5) - 24) for i in range(22)]
    groups = vicmap_hydro.CATALOGUE["groups"]
    ready = {
        "watercourse_stream": [
            ("MOCK CREEK", line(creek)),
            ("", line([(20, -400), (38, -300), (30, -200)])),
        ],
        "watercourse_drain": [
            ("", line([(-120, -47), (120, -47)])),
            ("MOCK DRAIN", line([(60, 60), (66, 160), (52, 230)])),
        ],
        "watercourse_channel_drain": [("", line([(-150, 90), (-150, 300)]))],
        "wetland_swamp": [("MOCK WETLAND WITH A LONG NAME", polygon(wavy(150, 205, 60, 88)))],
        "wb_lake": [("", polygon(box_ring(-62, -58, 14, 9)))],
        "wb_dam": [("", dot(-140, -240))],
    }
    layers = {name: [] for name in vicmap_hydro.LAYERS}
    n = 0
    for group in groups.values():
        layer = group["source"]
        kind = vicmap_hydro.LAYERS[layer]
        for k, code in enumerate(group["codes"]):
            spare = [
                (
                    "",
                    dot(-120 + 37 * ((n + k) % 7), -330 + 71 * (k % 8))
                    if kind == "Point"
                    else line([(-120 + 30 * k, 45), (-112 + 30 * k, 45)])
                    if kind == "LineString"
                    else polygon(box_ring(-200 - 40 * k, 200, 25, 18)),
                )
            ]
            for name, shape in ready.get(code, spare):
                n += 1
                layers[layer].append(
                    {
                        "type": "Feature",
                        "id": f"{layer}.{n}",
                        "geometry": shape,
                        "properties": {
                            "ufi": 76000001 + n,
                            "pfi": 76500001 + n,
                            "feature_quality_id": n % 4,
                            "create_date_ufi": stamp(400 + n),
                            "name": name or None,
                            "feature_type_code": code,
                        },
                    }
                )
    for layer, rows in layers.items():
        save(vicmap_hydro.CACHE / f"{layer}-0.json", collection(rows))
    vicmap_hydro.build()


def build():
    assert BOUNDS[0] < CENTRE[0] < BOUNDS[2] and HOMES
    rain.PERIODS = [("2011-02-01", "2011-02-28"), ("2022-01-01", LAST.isoformat())]
    rain.years.__defaults__ = (rain.PERIODS,)
    rain.source_files.__defaults__ = (GAUGES, rain.PERIODS, rain.RAIN_SERIES)
    gauges()
    wind()
    heat()
    hydro()
    print(len(text(list(GAUGES))), metres(*CENTRE))
