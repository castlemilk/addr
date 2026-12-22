"""Read the two installed address registers without guessing any unit links."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import statistics
import subprocess
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import shapely

from .geometry import words
from .sources import HERE, ROOT, check, digest, encode, parse

SCHEMA = """
CREATE TABLE parcel(key TEXT PRIMARY KEY, geometry TEXT NOT NULL);
CREATE TABLE address(
  uuid TEXT PRIMARY KEY, peer TEXT UNIQUE, id INTEGER NOT NULL, sal TEXT NOT NULL REFERENCES locality,
  title TEXT NOT NULL, unit TEXT, number TEXT, street TEXT NOT NULL, postcode TEXT NOT NULL,
  lon REAL NOT NULL, lat REAL NOT NULL, status TEXT NOT NULL, link TEXT NOT NULL,
  parcel TEXT REFERENCES parcel, area REAL, built REAL, grade REAL, canopy REAL, frontage REAL,
  roof REAL, street_sort TEXT NOT NULL, query TEXT NOT NULL, outside INTEGER NOT NULL);
CREATE INDEX street_name ON address(street,sal);
CREATE INDEX street ON address(sal,street,street_sort,uuid);
CREATE INDEX address_pin ON address(sal,lon,lat);
CREATE INDEX parcel_group ON address(sal,parcel);
CREATE VIRTUAL TABLE pin_index USING rtree(id,west,east,south,north);
CREATE TABLE issues(sal TEXT NOT NULL, kind TEXT NOT NULL, subject TEXT NOT NULL, details TEXT NOT NULL,
  PRIMARY KEY(sal,kind,subject));
CREATE INDEX review_kind ON issues(kind,sal);
"""


def readonly(file: Path):
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("pragma query_only=on")
    return closing(db)


def read_addresses(folder, geo):
    district, local = folder / "mooroolbark/current.sqlite", folder / "current.sqlite"
    files = [
        district,
        local,
        district.with_name("explore.sqlite"),
        local.with_name("explore.sqlite"),
        folder / "elevation.sqlite",
    ]
    hashes = {str(file.relative_to(folder)): digest(file) for file in files}
    links = parse(
        subprocess.run(
            ["node", HERE / "links.mjs", district, local, geo],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
    )
    matched = {v["peer"]: key for key, v in links.items() if v["state"] == "linked"}
    check(
        len(matched) == sum(v["state"] == "linked" for v in links.values()),
        "Repeated district link",
    )
    # Hash only the address projection, never read CRM keys, notes, or private evidence.
    with readonly(geo) as db:
        addresses = {
            r["id"]: dict(r)
            for r in db.execute("""
            SELECT id,uuid,full_address,lon,lat,state,suburb,number,unit,street,postcode
            FROM addresses ORDER BY id""")
        }
    hashes["addresses"] = hashlib.sha256(encode(addresses).encode()).hexdigest()
    with readonly(folder / "elevation.sqlite") as db:
        grades = dict(db.execute("select key,grade from lot where bearing is not null"))
    records, parcels, paired = {}, {}, set()
    for file in (local, district):
        with readonly(file.with_name("explore.sqlite")) as db:
            check(
                parse(
                    db.execute(
                        "SELECT value FROM metadata WHERE key='register'"
                    ).fetchone()[0]
                )
                == hashes[str(file.relative_to(folder))],
                "Stale Explorer index",
            )
            measurements = {
                row["uuid"]: row
                for row in db.execute("""
                SELECT a.uuid,a.id,a.name,a.lon,a.lat,a.metrics,s.key
                FROM address a LEFT JOIN site s ON s.surface=a.surface""")
            }
        with readonly(file) as db:
            sql = (
                """SELECT r.* FROM record r"""
                if file == local
                else """
                SELECT r.*,o.number,o.unit,o.street FROM record r JOIN official o ON o.pfi=r.address_id
                WHERE o.active AND o.numbered"""
            )
            for row in db.execute(sql + " ORDER BY r.address_id"):
                uid = row["uuid"]
                place = (
                    addresses[row["address_id"]]
                    if file == local
                    else dict(row, postcode="3138")
                )
                metric = measurements[uid]
                check(
                    all(
                        place[k] == row[k]
                        for k in (
                            "uuid",
                            "full_address",
                            "lon",
                            "lat",
                            "state",
                            "suburb",
                        )
                    )
                    and (row["address_id"], row["full_address"], row["lat"], row["lon"])
                    == (metric["id"], metric["name"], metric["lat"], metric["lon"]),
                    "Address index drift",
                )
                if file == district:
                    check(
                        uid == "vicmap-addr-" + str(row["address_id"]),
                        "Invalid Vicmap key",
                    )
                    if uid in matched:
                        check(
                            matched[uid] in records
                            and records[matched[uid]]["parcel"] == metric["key"],
                            "Link no longer points at the same lot",
                        )
                        paired.add(uid)
                        continue
                metrics = parse(metric["metrics"])
                parcel = metric["key"]
                if parcel and parcel not in parcels:
                    ids = parse(row["property_ids"])
                    check(len(ids) == 1, "Ambiguous lot key")
                    geom = db.execute(
                        "SELECT geometry FROM property p JOIN surface s ON p.surface=s.id WHERE p.id=?",
                        (ids[0],),
                    ).fetchone()[0]
                    check(
                        hashlib.sha256(geom.encode()).hexdigest() == parcel,
                        "Property outline changed",
                    )
                    parcels[parcel] = geom
                identity = links.get(uid, {})
                check(uid and uid not in records, "Duplicate address UUID")
                unit = re.sub(
                    r"^(UNIT|APT|SUITE)\s+",
                    "",
                    place["unit"] or "",
                    flags=re.IGNORECASE,
                )
                number, street = place["number"] or "", place["street"].strip()
                label = f"{unit} {number} {street}"
                order = re.sub(r"\d+", lambda m: m[0].zfill(10), number + " " + unit)
                records[uid] = {
                    "uuid": uid,
                    "peer": identity.get("peer"),
                    "id": row["address_id"],
                    "state": row["state"],
                    "suburb": row["suburb"],
                    "title": row["full_address"],
                    "unit": unit,
                    "number": number,
                    "street": street,
                    "postcode": place["postcode"],
                    "lon": row["lon"],
                    "lat": row["lat"],
                    "status": row["status"],
                    "link": identity.get("reason", "one_register"),
                    "parcel": parcel,
                    "area": metrics.get("lot"),
                    "built": metrics.get("built"),
                    "grade": grades.get(parcel),
                    "canopy": metrics.get("canopy"),
                    "frontage": metrics.get("frontage"),
                    "roof": metrics.get("savedRoof", metrics.get("aerialRoof")),
                    "street_sort": order,
                    "query": words(label),
                }
    check(paired == matched.keys(), "Missing linked district row")
    check(
        all(digest(f) == hashes[str(f.relative_to(folder))] for f in files),
        "Register changed while reading",
    )
    return records, parcels, hashes, len(paired)


def install(db, localities, inputs, folder, geo, manifest):
    lookup = defaultdict(set)
    for code, loc in localities.items():
        for alias in loc["aliases"]:
            lookup[loc["state"], words(alias)].add(code)
    records, parcels, hashes, paired = read_addresses(folder, geo)
    db.executemany("insert into parcel values (?,?)", parcels.items())
    grouped = defaultdict(list)
    for record in records.values():
        candidates = lookup[record.pop("state"), words(record.pop("suburb"))]
        if len(candidates) > 1:
            candidates = [
                k
                for k in candidates
                if record["postcode"] in localities[k]["postcodes"]
            ]
        check(len(candidates) == 1, f"Unmatched locality for {record['uuid']}")
        code = next(iter(candidates))
        record["sal"] = code
        grouped[code].append(record)
    for code, rows in grouped.items():
        boundary = shapely.from_wkb(
            inputs.execute("SELECT wkb FROM shape WHERE sal=?", (code,)).fetchone()[0]
        )
        shapely.prepare(boundary)
        for r in rows:
            r["outside"] = int(not shapely.intersects_xy(boundary, r["lon"], r["lat"]))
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
                        "INSERT INTO issues VALUES (?,?,?,?)",
                        (code, kind, r["uuid"], reason),
                    )
        db.executemany(
            """INSERT INTO address VALUES(
            :uuid,:peer,:id,:sal,:title,:unit,:number,:street,:postcode,:lon,:lat,:status,:link,:parcel,
            :area,:built,:grade,:canopy,:frontage,:roof,:street_sort,:query,:outside)""",
            rows,
        )
        sites = {r["parcel"]: r for r in rows if r["parcel"] is not None}
        stats = {}
        for k in ("area", "built", "grade", "canopy", "frontage"):
            values = [r[k] for r in sites.values() if r[k] is not None]
            stats[k] = {
                "count": len(values),
                "median": statistics.median(values) if values else None,
            }
        localities[code].update(
            properties=len(rows),
            sites=len(sites),
            benchmarks=stats,
            analysed=sum(r["area"] is not None for r in rows),
            aliasesLinked=sum(bool(r["peer"]) for r in rows),
        )
    db.execute("INSERT INTO pin_index SELECT rowid,lon,lon,lat,lat FROM address")
    counts = Counter(r["sal"] for r in records.values())
    manifest.update(
        registers=hashes,
        installed=dict(counts),
        sourceEntries=len(records) + paired,
        linkedPairs=paired,
        addresses=len(records),
        parcels=len(parcels),
    )
    check(
        len(counts) >= 19 and manifest["sourceEntries"] >= 42531,
        "Incomplete installed property release",
    )
    check(
        db.execute(
            "SELECT sal,peer FROM address WHERE uuid='32db808e-1bd3-454c-a020-8512ee05b6e5'"
        ).fetchone()
        == ("21755", "vicmap-addr-50999467"),
        "Cambridge Road link changed",
    )
    return records
