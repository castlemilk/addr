"""Write the made-up country as a suburb release, with the schema, checks and packing of the real one.

The real builder only accepts all 15,329 ABS localities, so this joins the same steps for fewer of them.
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import shapely

from scripts.suburbs import evidence, release, valuation
from scripts.suburbs.geometry import words
from scripts.suburbs.sources import digest, encode

FIELDS = [
    "amenities",
    "connectivity",
    "census",
    "council",
    "market",
    "listings",
    "elevation",
    "hazards",
    "heat",
    "planning",
    "neighbours",
    "benchmarks",
    "tolerance",
    "fallback",
]


def write(source: Path, base: Path):
    world = json.loads(source.read_text())
    places, label = world["suburbs"], world["label"]
    file = base / "releases" / "draft.sqlite"
    file.parent.mkdir(parents=True, exist_ok=True)
    for old in file.parent.iterdir():
        old.unlink()
    with closing(release.sqlite3.connect(file)) as db:
        db.executescript(release.SCHEMA)
        for c in world["councils"]:
            evidence.validate_layer("councils", c["info"])
            db.execute(
                "INSERT INTO council VALUES(?,?)", (c["code"], encode(c["info"]))
            )
        for s in places:
            for key, layer in (
                ("amenities", "amenities"),
                ("nbn", "connectivity"),
                ("elevation", "elevation"),
                ("archetypes", "character"),
            ):
                evidence.validate_layer(key, s[layer])
            evidence.validate_layer(
                "hazards",
                {k: v for k, v in s["hazards"].items() if not k.endswith("Source")},
            )
            if s["planning"]:
                evidence.validate_layer("planning", s["planning"])
            evidence.validate_layer(
                "lga",
                {
                    k: s["council"][k]
                    for k in ("lga", "share", "overlaps")
                    if k in s["council"]
                },
            )
            terms = " ".join(
                dict.fromkeys(
                    [words(x) for x in s["aliases"]]
                    + [s["state"].lower()]
                    + s["postcodes"]
                )
            )
            row = db.execute(
                "INSERT INTO locality(sal,state,slug,name,terms) VALUES(?,?,?,?,?)",
                (s["sal"], s["state"], s["slug"], words(s["name"]), " " + terms),
            ).lastrowid
            west, south, east, north = s["bounds"]
            db.execute(
                "INSERT INTO geo_index VALUES(?,?,?,?,?)",
                (row, west, east, south, north),
            )
            db.executemany(
                "INSERT INTO postcode VALUES(?,?)",
                [(p, s["sal"]) for p in s["postcodes"]],
            )
            if s["geometry"]:
                shape = encode(s["geometry"])
                db.execute(
                    "INSERT INTO boundary VALUES(?,?,?)", (s["sal"], shape, shape)
                )
        drawn = db.execute(
            "SELECT state,count(*) FROM boundary JOIN locality USING(sal) GROUP BY state"
        )
        evidence.STATES = dict(drawn.fetchall())
        release.pack_map(db)
        records, sources = addresses(db, {s["sal"]: s for s in places}, world)
        for s in places:
            h = release.headline(s)
            values = [
                h[k]
                for k in [
                    "population",
                    "medianIncome",
                    "price",
                    "growth",
                    "medianRent",
                    "amenityScore",
                    "elevationM",
                    "floodPercent",
                    "bushfirePercent",
                    "planningCoverage",
                    "addresses",
                ]
            ]
            db.execute(
                """UPDATE locality SET summary=?,population=?,income=?,price=?,growth=?,rent=?,amenities=?,
                elevation=?,flood=?,bushfire=?,planning=?,properties=? WHERE sal=?""",
                (encode(h), *values, s["sal"]),
            )
            db.execute(
                "INSERT INTO profile VALUES(?,?)",
                (s["sal"], encode({k: s.get(k) for k in FIELDS})),
            )
            for price in s["market"]:
                if abs(price["growth"] or 0) >= 30:
                    detail = f"{price['growth']:+.2f}% year on year"
                    db.execute(
                        "INSERT INTO issues VALUES(?,'price',?,?)",
                        (s["sal"], price["period"], detail),
                    )
        for sal in world["replanned"]:
            db.execute(
                "INSERT INTO issues VALUES(?,'planning',?,'Planning record changed')",
                (sal, sal),
            )
        one = lambda sql: db.execute(sql).fetchone()[0]
        manifest = {
            "schema": 1,
            "createdAt": world["createdAt"],
            "mock": True,
            "mapFormat": "ring-delta-6",
            "sources": world["sources"],
            "geographicLocalities": len(places),
            "sourceEntries": len(records) + one("SELECT count(peer) FROM address"),
            "linkedPairs": one("SELECT count(peer) FROM address"),
            "addresses": len(records),
            "parcels": one("SELECT count(*) FROM parcel"),
            "installed": dict(Counter(r["sal"] for r in records.values())),
            "marketRows": sum(len(s["market"]) for s in places),
            "marketLocalities": sum(bool(s["market"]) for s in places),
            "official": {},
            "excluded": {},
            "transactions": 0,
        }
        if world["sales"]:
            valuation.install(db, world["sales"], records, manifest)
        manifest["issues"] = dict(
            db.execute("SELECT kind,count(*) FROM issues GROUP BY kind")
        )
        manifest["states"] = dict(
            db.execute("SELECT state,count(*) FROM locality GROUP BY state")
        )
        manifest["coverage"] = {
            k: one(f"SELECT count({k}) FROM locality")
            for k in [
                "population",
                "income",
                "price",
                "rent",
                "flood",
                "bushfire",
                "planning",
                "elevation",
            ]
        } | {
            "profilePlanning": sum(bool(s["planning"]) for s in places),
            "installed": len(manifest["installed"]),
        }
        for item in manifest["sources"]:
            item["count"] = sources.get(item["id"], item["count"])
            if label not in item["attribution"]:
                raise ValueError("Every mock source says it is made up")
        db.execute("INSERT INTO manifest VALUES(?)", (encode(manifest),))
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("A mock record names a suburb that isn't there")
        db.execute("ANALYZE")
        db.commit()
    version = digest(file)
    file.rename(release.file_for(base, version))
    (base / "current.json").write_text(
        encode({"active": version, "previous": None, "changedAt": world["createdAt"]})
    )
    print(version)


def addresses(db, places, world):
    """The register's own rules for a pin outside its suburb, a lot that didn't match and a suburb's medians."""
    records, grouped = {}, defaultdict(list)
    db.executemany("INSERT INTO parcel VALUES(?,?)", world["parcels"].items())
    for row in world["addresses"]:
        records[row["uuid"]] = row
        grouped[row["sal"]].append(row)
    for sal, rows in grouped.items():
        place = places[sal]
        shape = shapely.from_geojson(json.dumps(place["geometry"]))
        shapely.prepare(shape)
        for r in rows:
            r["query"] = words(f"{r['unit']} {r['number']} {r['street']}")
            r["outside"] = int(not shapely.intersects_xy(shape, r["lon"], r["lat"]))
            for kind, flag, reason in (
                ("boundary", r["outside"], "Address pin outside ABS 2021 locality"),
                ("unmatched", not r["parcel"], "No single mapped parcel"),
                (
                    "identity",
                    r["link"] not in ("one_register", "name_and_property"),
                    r["link"],
                ),
                (
                    "attributes",
                    r["status"] in ("boundary_review", "address_point_outside"),
                    r["status"],
                ),
            ):
                if flag:
                    db.execute(
                        "INSERT INTO issues VALUES(?,?,?,?)",
                        (sal, kind, r["uuid"], reason),
                    )
        db.executemany(
            """INSERT INTO address VALUES(:uuid,:peer,:id,:sal,:title,:unit,:number,:street,:postcode,:lon,:lat,:status,:link,
            :parcel,:area,:built,:grade,:canopy,:frontage,:roof,:street_sort,:query,:outside)""",
            rows,
        )
        sites = {r["parcel"]: r for r in rows if r["parcel"]}
        values = {
            k: [r[k] for r in sites.values() if r[k] is not None]
            for k in ["area", "built", "grade", "canopy", "frontage"]
        }
        place.update(
            properties=len(rows),
            sites=len(sites),
            benchmarks={
                k: {"count": len(v), "median": statistics.median(v) if v else None}
                for k, v in values.items()
            },
            analysed=sum(r["area"] is not None for r in rows),
            aliasesLinked=sum(bool(r["peer"]) for r in rows),
        )
    db.execute("INSERT INTO pin_index SELECT rowid,lon,lon,lat,lat FROM address")
    return records, {"addresses": len(records)}


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(sys.argv[2]))
