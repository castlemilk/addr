"""Immutable suburb snapshots. A single atomic pointer switches every reader."""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import os
import re
import sqlite3
import tempfile
from contextlib import closing, contextmanager

from . import evidence, registry
from .geometry import words
from .sources import atomic, check, digest, encode, now, parse

SCHEMA = (
    """
PRAGMA user_version=1;
PRAGMA foreign_keys=ON;
CREATE TABLE manifest(document TEXT NOT NULL);
CREATE TABLE locality(
 sal TEXT PRIMARY KEY, state TEXT NOT NULL, slug TEXT NOT NULL, name TEXT NOT NULL,
 terms TEXT NOT NULL, summary TEXT, population INTEGER, income REAL, price REAL, growth REAL, rent REAL,
 amenities REAL, elevation REAL, flood REAL, bushfire REAL, planning REAL, properties INTEGER,
 UNIQUE(state,slug));
CREATE INDEX name_idx ON locality(name);
CREATE INDEX population_idx ON locality(population DESC);
CREATE INDEX installed_idx ON locality(properties DESC);
CREATE TABLE postcode(postcode TEXT, sal TEXT REFERENCES locality, PRIMARY KEY(postcode,sal)) WITHOUT ROWID;
CREATE VIRTUAL TABLE geo_index USING rtree(id,west,east,south,north);
CREATE TABLE boundary(sal TEXT PRIMARY KEY REFERENCES locality,preview TEXT,detail TEXT);
CREATE TABLE profile(sal TEXT PRIMARY KEY REFERENCES locality,evidence TEXT NOT NULL);
CREATE TABLE council(code TEXT PRIMARY KEY,info TEXT NOT NULL);
CREATE TABLE comparable(id TEXT PRIMARY KEY,sal TEXT REFERENCES locality,uuid TEXT,sold_on TEXT,
                         summary TEXT NOT NULL,split TEXT NOT NULL);
CREATE INDEX dated_sales ON comparable(sal,sold_on);
CREATE TABLE validation(sal TEXT,kind TEXT,report TEXT NOT NULL,PRIMARY KEY(sal,kind));
CREATE TABLE appraisal(uuid TEXT PRIMARY KEY REFERENCES address,sal TEXT REFERENCES locality,kind TEXT,evidence TEXT);
CREATE TABLE map_part(state TEXT PRIMARY KEY,body BLOB NOT NULL);
"""
    + registry.SCHEMA
)


def headline(loc):
    market = loc["market"][-1] if loc["market"] else {}
    census = loc["census"]
    return {
        "salCode": loc["sal"],
        "state": loc["state"],
        "name": loc["name"],
        "slug": loc["slug"],
        "officialName": loc["official"],
        "aliases": loc["aliases"],
        "postcodes": loc["postcodes"],
        "lon": loc["lon"],
        "lat": loc["lat"],
        "bounds": loc["bounds"],
        "areaKm2": loc["areaKm2"],
        "character": loc["character"],
        "population": census["population"],
        "medianAge": census["median_age"],
        "medianIncome": census["median_weekly_hhd_income"],
        "medianRent": census["median_weekly_rent"],
        "price": market.get("value"),
        "period": market.get("period"),
        "frequency": market.get("frequency"),
        "growth": market.get("growth"),
        "amenityScore": loc["amenities"].get("amenityDensityScore"),
        "elevationM": loc["elevation"]["elevationMedianM"],
        "floodPercent": loc["hazards"]["floodPlanningSharePct"],
        "bushfirePercent": loc["hazards"]["bushfireProneSharePct"],
        "planningCoverage": (loc["planning"] or {}).get("zoningCoveragePct"),
        "zone": (loc["planning"] or {}).get("dominantZoneFamily"),
        "addresses": loc.get("properties", 0),
        "analysed": loc.get("analysed", 0),
        "linkedPairs": loc.get("aliasesLinked", 0),
        "sites": loc.get("sites", 0),
    }


def pack_map(db):
    """Display only. Quantise to 1e-6 degree and delta encode the rings separately."""
    for state in evidence.STATES:
        parts = []
        sql = "SELECT sal,preview FROM boundary JOIN locality USING(sal) WHERE state=? ORDER BY sal"
        for sal, payload in db.execute(sql, (state,)):
            geo = parse(payload)
            polygons = (
                [geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"]
            )
            rings = []
            for polygon in polygons:
                for ring in polygon:
                    x, y = 0, 0
                    path = []
                    for lon, lat in ring[:-1]:
                        a, b = round(lon * 1e6), round(lat * 1e6)
                        path.extend((a - x, b - y))
                        x, y = a, b
                    check(len(path) >= 6, "Invalid preview ring")
                    rings.append(path)
            parts.append([sal, rings])
        check(len(parts) == evidence.STATES[state], "Missing map features")
        body = gzip.compress(encode(parts).encode(), compresslevel=6, mtime=0)
        db.execute("INSERT INTO map_part VALUES(?,?)", (state, body))


def create_release(db, shorted, folder, register, geo, sales, previous=None):
    manifest = {"schema": 1, "createdAt": now(), "sources": []}
    db.executescript(SCHEMA)
    with registry.readonly(folder / "boundaries.sqlite") as inputs:
        locations = evidence.load_geo(inputs, shorted, folder, manifest)
        councils = evidence.layers(shorted, locations, manifest)
        unlinked = evidence.markets(folder / "official.jsonl", locations, manifest)
        # Unmatched rows are accounted for in the manifest only. They cannot
        # become market evidence by virtue of a coincidental spelling match.
        manifest["unmatchedMarketRegions"] = len({r["region_code"] for r in unlinked})
        db.executemany(
            "INSERT INTO council VALUES(?,?)",
            [(k, encode(v)) for k, v in councils.items()],
        )
        for sal, loc in locations.items():
            terms = " ".join(
                dict.fromkeys(
                    [words(x) for x in loc["aliases"]]
                    + [loc["state"].lower()]
                    + loc["postcodes"]
                )
            )
            db.execute(
                "INSERT INTO locality(sal,state,slug,name,terms) VALUES (?,?,?,?,?)",
                (sal, loc["state"], loc["slug"], words(loc["name"]), " " + terms),
            )
            idx = db.execute("SELECT last_insert_rowid()").fetchone()[0]
            west, south, east, north = loc["bounds"]
            db.execute(
                "INSERT INTO geo_index VALUES (?,?,?,?,?)",
                (idx, west, east, south, north),
            )
            db.executemany(
                "INSERT INTO postcode VALUES (?,?)",
                [(p, sal) for p in loc["postcodes"]],
            )
        db.executemany(
            "INSERT INTO boundary VALUES (?,?,?)",
            inputs.execute("SELECT sal,preview,detail FROM shape"),
        )
        pack_map(db)
        records = registry.install(db, locations, inputs, register, geo, manifest)
        manifest["sources"].append(
            evidence.credit(
                "addresses",
                len(records),
                hashlib.sha256(encode(manifest["registers"]).encode()).hexdigest(),
                "Installed register",
            )
        )
    old = {}
    if previous:
        with registry.readonly(previous) as prior:
            old = {
                k: parse(doc)["planning"]
                for k, doc in prior.execute("select sal,evidence from profile")
            }
    for sal, loc in locations.items():
        h = headline(loc)
        db.execute(
            """UPDATE locality SET summary=?, population=?,income=?,price=?,growth=?,rent=?,amenities=?,
                   elevation=?,flood=?,bushfire=?,planning=?,properties=? WHERE sal=?""",
            (
                encode(h),
                h["population"],
                h["medianIncome"],
                h["price"],
                h["growth"],
                h["medianRent"],
                h["amenityScore"],
                h["elevationM"],
                h["floodPercent"],
                h["bushfirePercent"],
                h["planningCoverage"],
                h["addresses"],
                sal,
            ),
        )
        payload = {
            key: loc.get(key)
            for key in (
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
            )
        }
        db.execute("INSERT INTO profile VALUES (?,?)", (sal, encode(payload)))
        if sal in old and old[sal] != loc["planning"]:
            db.execute(
                "INSERT INTO issues VALUES (?,?,?,?)",
                (sal, "planning", sal, "Planning record changed"),
            )
        for price in loc["market"]:
            if abs(price["growth"] or 0) >= 30:
                db.execute(
                    "INSERT INTO issues VALUES (?,?,?,?)",
                    (
                        sal,
                        "price",
                        price["period"],
                        f"{price['growth']:+.2f}% year on year",
                    ),
                )
    manifest["transactions"] = 0
    if sales:
        from .valuation import install

        install(db, sales, records, manifest)
    manifest["mapFormat"] = "ring-delta-6"
    manifest["issues"] = dict(
        db.execute("SELECT kind,count(*) FROM issues GROUP BY kind")
    )
    manifest["states"] = dict(
        db.execute("SELECT state,count(*) FROM locality GROUP BY state")
    )
    manifest["coverage"] = {
        k: db.execute(f"SELECT count({k}) FROM locality").fetchone()[0]
        for k in (
            "population",
            "income",
            "price",
            "rent",
            "flood",
            "bushfire",
            "planning",
            "elevation",
        )
    }
    manifest["coverage"]["profilePlanning"] = sum(
        bool(r["planning"]) for r in locations.values()
    )
    manifest["coverage"]["installed"] = len(manifest["installed"])
    db.execute("INSERT INTO manifest VALUES (?)", (encode(manifest),))
    db.execute("ANALYZE")
    db.commit()
    return manifest


def reconcile(db, doc):
    """Cross-check each published count against the immutable records it names."""
    stats = {s["id"]: s for s in doc["sources"]}
    check(
        len(stats) == len(doc["sources"])
        and stats.keys() <= (evidence.CREDITS.keys() | {"transactions"}),
        "Duplicate or unapproved source in manifest",
    )
    national = {
        "boundaries",
        "postcodes",
        "nbn",
        "archetypes",
        "elevation",
        "amenities",
        "lga",
        "hazards",
        "census",
    }
    check(
        national <= stats.keys()
        and all(stats[k]["count"] == doc["geographicLocalities"] for k in national),
        "Missing locality input",
    )
    for key, ref in stats.items():
        check(
            ref["attribution"]
            and ref["licence"]
            and ref["vintage"]
            and ref["count"] > 0
            and re.fullmatch("[a-f0-9]{64}", ref["sha256"]),
            "Incomplete source credit",
        )
        if key in evidence.CREDITS:
            check(ref["licence"] == evidence.CREDITS[key][1], "Source terms changed")

    def one(sql):
        return db.execute(sql).fetchone()[0]

    check(
        doc["geographicLocalities"] == sum(evidence.STATES.values())
        and doc["states"]
        == dict(db.execute("SELECT state,count(*) FROM locality GROUP BY state"))
        and doc["geographicLocalities"]
        == one("SELECT count(DISTINCT sal) FROM postcode")
        and stats["councils"]["count"] == one("SELECT count(*) FROM council")
        and stats["planning"]["count"]
        == doc["coverage"]["profilePlanning"]
        == one("SELECT count(json_extract(evidence,'$.planning')) FROM profile")
        and doc["marketLocalities"] == one("SELECT count(price) FROM locality"),
        "Geographic counts do not reconcile",
    )
    check(
        doc["installed"]
        == dict(db.execute("SELECT sal,count(*) FROM address GROUP BY sal"))
        == dict(db.execute("SELECT sal,properties FROM locality WHERE properties>0"))
        and stats["addresses"]["count"] == doc["addresses"]
        and doc["linkedPairs"] == one("SELECT count(peer) FROM address")
        and doc["parcels"] == one("SELECT count(*) FROM parcel")
        and not db.execute(
            "SELECT 1 FROM address a JOIN address b ON a.uuid=b.peer LIMIT 1"
        ).fetchone(),
        "Locality and register totals differ",
    )
    check(
        doc["issues"]
        == dict(db.execute("SELECT kind,count(*) FROM issues GROUP BY kind"))
        and not db.execute(
            "SELECT 1 FROM issues LEFT JOIN locality USING(sal) WHERE state IS NULL LIMIT 1"
        ).fetchone(),
        "Inconsistent issue queue",
    )
    for field in (
        "population",
        "income",
        "price",
        "rent",
        "flood",
        "bushfire",
        "planning",
        "elevation",
    ):
        check(
            doc["coverage"][field] == one(f"SELECT count({field}) FROM locality"),
            "Unexpected coverage for " + field,
        )
    for key in evidence.VG:
        check(
            stats[key]["count"] == doc["official"][key] - doc["excluded"].get(key, 0),
            "Inconsistent market source totals",
        )
    check(
        doc["official"].get("shorted_listing_count", 0)
        == stats.get("listings", {}).get("count", 0)
        == one("SELECT count(json_extract(evidence,'$.listings')) FROM profile"),
        "Listing totals differ",
    )
    check(
        doc["transactions"] == stats.get("transactions", {}).get("count", 0)
        and not db.execute(
            "SELECT 1 FROM comparable WHERE split <> 'train' LIMIT 1"
        ).fetchone(),
        "Unexpected transaction evidence",
    )
    if not doc["transactions"]:
        check(
            not one("SELECT count(*) FROM appraisal")
            and not one("SELECT count(*) FROM validation"),
            "A valuation requires an authorised source",
        )


def validate(db, previous=None):
    check(
        db.execute("PRAGMA user_version").fetchone()[0] == 1,
        "Unsupported release format",
    )
    check(
        db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        and not db.execute("PRAGMA foreign_key_check").fetchone(),
        "Corrupt release",
    )
    doc = parse(db.execute("SELECT document FROM manifest").fetchone()[0])

    def count(table):
        return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    check(
        set(doc["official"])
        <= set(evidence.VG)
        | {"abs_census_2021", "abs_census_2021_gcp", "shorted_listing_count"},
        "Snapshot contains an unsupported source",
    )
    check(
        doc["states"] == evidence.STATES
        and all(
            count(t) == 15329 for t in ("locality", "profile", "boundary", "geo_index")
        ),
        "Incomplete geography",
    )
    reconcile(db, doc)
    check(
        doc.get("mapFormat") == "ring-delta-6"
        and count("map_part") == len(doc["states"]),
        "Missing overview geometry",
    )
    for state, body in db.execute("SELECT state,body FROM map_part"):
        shapes = parse(gzip.decompress(body))
        check(
            [r[0] for r in shapes]
            == [
                s
                for (s,) in db.execute(
                    "SELECT sal FROM locality WHERE state=? ORDER BY sal", (state,)
                )
            ]
            and all(
                rings and all(len(r) >= 6 and len(r) % 2 == 0 for r in rings)
                for _, rings in shapes
            ),
            "Invalid or missing map localities",
        )
    check(
        count("address") == count("pin_index") == doc["addresses"]
        and doc["sourceEntries"] == doc["addresses"] + doc["linkedPairs"]
        and count("comparable") == doc["transactions"],
        "Property reconciliation failed",
    )
    check(
        db.execute(
            "SELECT count(*) FROM locality WHERE json_extract(summary,'$.salCode') IS NOT sal "
            "OR json_extract(summary,'$.state') IS NOT state OR json_extract(summary,'$.addresses') IS NOT properties"
        ).fetchone()[0]
        == 0,
        "Inconsistent locality reference",
    )
    check(
        sum(doc["official"].get(k, 0) - doc["excluded"].get(k, 0) for k in evidence.VG)
        == doc["marketRows"]
        == db.execute(
            "SELECT sum(json_array_length(evidence,'$.market')) FROM profile"
        ).fetchone()[0],
        "Market totals do not reconcile",
    )
    check(
        db.execute(
            "SELECT sal FROM locality WHERE state='VIC' AND slug='mooroolbark' AND price>0"
        ).fetchone()[0]
        == "21755",
        "Reference locality missing",
    )
    if previous:
        check(
            doc["installed"].keys() >= previous["installed"].keys(),
            "Lost an installed locality",
        )
        for k, n in previous["installed"].items():
            check(doc["installed"][k] >= n * 0.98, "Address regression for SAL " + k)
        before = {s["id"]: s for s in previous["sources"]}
        after = {s["id"]: s for s in doc["sources"]}
        for k in (*evidence.VG, "listings"):
            if k in before:
                check(
                    k in after
                    and after[k]["vintage"] >= before[k]["vintage"]
                    and after[k]["count"] >= before[k]["count"] * 0.98,
                    "Market vintage or coverage regressed for " + k,
                )
        for k in (
            "marketLocalities",
            "marketRows",
            "addresses",
            "linkedPairs",
            "transactions",
        ):
            check(doc[k] >= previous[k] * 0.98, f"Coverage regression in {k}")
        for k, value in previous["coverage"].items():
            check(doc["coverage"][k] >= value * 0.98, f"Coverage regression in {k}")
    return doc


def pointer(base):
    path = base / "current.json"
    return parse(path.read_bytes()) if path.exists() else {}


def file_for(base, version):
    check(
        isinstance(version, str) and re.fullmatch("[a-f0-9]{64}", version),
        "Invalid release identifier",
    )
    return base / "releases" / (version + ".sqlite")


def verify(base, version, previous=None):
    file = file_for(base, version)
    check(digest(file) == version, "Release checksum differs")
    with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
        return validate(db, previous)


def publish(base, version, rollback=False):
    old = pointer(base)
    prev = old.get("active")
    check(
        not rollback or version == old.get("previous"), "No previous release to restore"
    )
    baseline = verify(base, prev) if prev and not rollback else None
    manifest = verify(base, version, baseline)
    if prev != version:
        atomic(
            base / "current.json",
            encode({"active": version, "previous": prev, "changedAt": now()}).encode(),
        )
    return manifest


@contextmanager
def writer(base):
    base.mkdir(parents=True, exist_ok=True)
    with (base / "refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def build(base, shorted, register, geo, sales, activate):
    path = base / "releases"
    path.mkdir(parents=True, exist_ok=True)
    current = pointer(base).get("active")
    previous = file_for(base, current) if current else None
    baseline = verify(base, current) if current else None
    with tempfile.NamedTemporaryFile(dir=path) as tmp:
        with closing(sqlite3.connect(tmp.name)) as db:
            create_release(
                db, shorted, base / "sources", register, geo, sales, previous
            )
            doc = validate(db, baseline)
        os.fsync(tmp.fileno())
        version = hashlib.file_digest(tmp, "sha256").hexdigest()
        target = file_for(base, version)
        if not target.exists():
            os.link(tmp.name, target)
        verify(base, version)
        atomic(target.with_suffix(".json"), (encode(doc) + "\n").encode())
    if activate:
        publish(base, version)
    return version, doc
