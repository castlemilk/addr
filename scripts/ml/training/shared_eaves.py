"""Freeze local, independently mapped address contacts. This is a join hint,
never authority to merge addresses or to redraw a title boundary.
"""

import json
import math
import sqlite3
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely.geometry import Point, shape
from shapely.ops import linemerge, transform

from . import replay_corner_completion as base
from .train_step_chain import OUT, digest, read, write

DATABASE = Path("data/property-register/current.sqlite")


def native(lon, lat):
    return (lon / 360 + 0.5) * 2**28, (
        0.5 - math.asinh(math.tan(math.radians(lat))) / (2 * math.pi)
    ) * 2**28


def collect(db):
    # A building footprint with different property pins on different
    # adjoining surfaces. These are independent of the scored outlines.
    query = """
    select distinct s.id, s.geometry, r.address_id,r.full_address,r.lon,r.lat,
           p.id,r.status,i.footprint,i.share,i.supported
    from record r join json_each(r.property_ids) a
    join property p on p.id=a.value join surface s on s.id=p.surface
    join json_each(r.pin_footprints) f
    join intersection i on i.surface=s.id and i.footprint=f.value
    where r.suburb='MOOROOLBARK' and r.status='boundary_review' and i.share>.15
    order by s.id,r.address_id
    """
    buildings = defaultdict(dict)
    for sid, geom, aid, addr, lon, lat, pid, status, fid, share, ok in db.execute(query):
        buildings[fid][sid] = (
            geom,
            dict(
                address=addr,
                record=aid,
                property=pid,
                status=status,
                share=share,
                pin=native(lon, lat),
                singlePropertyMatch=bool(ok),
            ),
        )
    result = []
    for fid, members in buildings.items():
        for (g1, a), (g2, b) in combinations(members.values(), 2):
            common = shape(json.loads(g1)).boundary.intersection(shape(json.loads(g2)).boundary)
            if common.is_empty or common.geom_type not in ("LineString", "MultiLineString"):
                continue
            if common.geom_type == "MultiLineString":
                common = linemerge(common)
                if common.geom_type != "LineString":
                    continue
            line = transform(native, common)
            if line.length >= 28:
                result.append((fid, a, b, line))
    return result


def freeze():
    cases = read(base.ASSOCIATION / "predictions.json")
    src = read(base.PREV / "predictions.json")["rows"]
    con = sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = collect(con)
    finally:
        con.close()
    output = {}
    for k, item in cases["rows"].items():
        origin = np.asarray(src[k]["frame"]["bounds"][:2])
        p = base.polygon(item["footprint"])
        offset = np.asarray(item["origin"])
        centre = origin + np.array(p.centroid.coords)[0] + offset
        contacts = []
        for fid, a, b, line in rows:
            if abs(a["pin"][0] - centre[0]) > 400 or abs(a["pin"][1] - centre[1]) > 400:
                continue
            for main, other in ((a, b), (b, a)):
                if not p.contains(Point(main["pin"] - origin - offset)) or p.covers(
                    Point(other["pin"] - origin - offset)
                ):
                    continue
                if line.distance(Point(centre)) > 200:
                    continue

                def locate(r, origin=origin):
                    return dict(r, pin=(r["pin"] - origin).tolist())

                contacts.append(
                    dict(
                        main=locate(main),
                        neighbour=locate(other),
                        footprint=fid,
                        shared=(np.array(line.coords) - origin).tolist(),
                    )
                )
        if contacts:
            output[k] = contacts
    print("Contacts", len(rows), "with an input", len(output))
    write(
        OUT / "contacts.json",
        dict(
            database=str(DATABASE),
            sha=digest(DATABASE),
            earlier=digest(base.ASSOCIATION / "predictions.json"),
            rows=output,
        ),
    )


if __name__ == "__main__":
    freeze()
