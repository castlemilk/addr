"""Suburb import and valuation tests. No real transactions, live service or network."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sqlite3
from contextlib import closing

import pytest
from scripts.suburbs import evidence, geometry, release, sources, valuation

TODAY = dt.datetime.now(dt.UTC).date()
COLUMNS = [
    "id",
    "sal_code",
    "uuid",
    "label",
    "sold_on",
    "price",
    "type",
    "land_m2",
    "building_m2",
    "lon",
    "lat",
    "split",
]


def samples():
    data, records = [], {}
    for i in range(29):
        uuid = f"addr-{i}"
        role = "train" if i < 8 else "test" if i < 28 else "subject"
        sold = TODAY - dt.timedelta(days=46 if i < 8 else 4)
        records[uuid] = {
            "uuid": uuid,
            "peer": f"second-{i}",
            "parcel": f"lot-{i}",
            "sal": "21755",
            "outside": 0,
            "lon": 145.3 + i * 0.00015,
            "lat": -37.775,
        }
        data.append(
            {
                "id": f"sample-{i}",
                "sal_code": "21755",
                "uuid": uuid,
                "label": f"Fixture {i}",
                "sold_on": "" if role == "subject" else sold.isoformat(),
                "price": "" if role == "subject" else "900000",
                "type": "house",
                "land_m2": "600",
                "building_m2": "160",
                "lon": str(records[uuid]["lon"]),
                "lat": "-37.775",
                "split": role,
            }
        )
    return data, records


def authorise(folder, data, source="Synthetic test publisher"):
    path = folder / "fixture.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(data)
    consent = folder / "approval.json"
    consent.write_text(
        json.dumps(
            {
                "source": source,
                "sha256": sources.digest(path),
                "licence": "Temporary test only",
                "permittedUse": "addr-comparable-redistribution",
                "attribution": "Fictional records",
                "asOf": TODAY.isoformat(),
            }
        )
    )
    return path, consent


def install(db, folder, data, records):
    db.executescript(release.SCHEMA)
    db.execute(
        "INSERT INTO locality(sal,slug,state,name,terms) VALUES ('21755','fixture','VIC','fixture','fixture')"
    )
    for rec in records.values():
        db.execute("INSERT OR IGNORE INTO parcel VALUES (?, '{}')", (rec["parcel"],))
        db.execute(
            """INSERT INTO address(uuid,peer,id,sal,title,number,street,postcode,lon,lat,status,link,parcel,
                          street_sort,query,outside) VALUES (:uuid,:peer,1,:sal,'Example','1','Street','3138',:lon,
                          :lat,'ready','one_register',:parcel,'1','1',:outside)""",
            rec,
        )
    manifest = {"sources": []}
    valuation.install(db, sources.transactions(*authorise(folder, data)), records, manifest)
    return manifest


def report(db):
    return json.loads(db.execute("SELECT report FROM validation WHERE kind='house'").fetchone()[0])


def appraisal(db):
    return json.loads(db.execute("SELECT evidence FROM appraisal").fetchone()[0])


def test_synthetic_holdout_and_subject(tmp_path):
    data, records = samples()
    data[-1]["uuid"] = "second-28"
    with closing(sqlite3.connect(":memory:")) as db:
        doc = install(db, tmp_path, data, records)
        assert (
            doc["transactions"] == 8 == db.execute("SELECT count(*) FROM comparable").fetchone()[0]
        )
        assert db.execute("SELECT count(*) FROM issues WHERE kind='comparable'").fetchone()[0] == 8
        assert report(db) == {
            "asOf": TODAY.isoformat(),
            "heldOut": 20,
            "tested": 20,
            "coverage": 100,
            "intervalCoverage": 100,
            "medianError": 0,
            "passed": True,
        }
        estimate = appraisal(db)
        assert estimate["low"] == 765000 and estimate["high"] == 1035000
        matches = estimate["matches"]
        assert len(matches) == 8 and all(
            m["id"] in {f"sample-{i}" for i in range(8)} for m in matches
        )
        assert 200 < matches[0]["distanceM"] < matches[-1]["distanceM"] < 500
        assert db.execute("SELECT uuid FROM appraisal").fetchone()[0] == "addr-28"
        assert "Fixture 27" not in "".join(db.iterdump())


@pytest.mark.parametrize(
    "change,reason",
    [
        ("declining", "error"),
        ("few", "minimum"),
        ("same_site", "match"),
        ("far_away", "match"),
        ("different_type", "match"),
        ("no_test", "minimum"),
        ("old", "match"),
        ("building", "match"),
        ("land", "match"),
        ("partial", "coverage"),
        ("volatile", "interval"),
    ],
)
def test_gate_refuses_unvalidated_ranges(tmp_path, change, reason):
    data, records = samples()
    if change == "declining":
        for row in data[8:28]:
            row["price"] = "650000"
    if change == "volatile":
        for row in data[8:13]:
            row["price"] = "1450000"
    if change == "few":
        del data[27]
    if change == "same_site":
        records["addr-28"]["parcel"] = "lot-0"
        del data[5:8]
    if change == "far_away":
        records["addr-28"]["lon"] = 145.345
        data[-1]["lon"] = "145.345"
    if change == "different_type":
        data[-1]["type"] = "unit"
    if change == "no_test":
        del data[8:28]
    if change == "old":
        for row in data[:8]:
            row["sold_on"] = (TODAY - dt.timedelta(days=366)).isoformat()
    if change == "building":
        data[-1]["building_m2"] = "220"
    if change == "land":
        data[-1]["land_m2"] = "800"
    if change == "partial":
        for i in range(8, 15):
            data[i]["land_m2"] = "970"
    with closing(sqlite3.connect(":memory:")) as db:
        install(db, tmp_path, data, records)
        assert "low" not in appraisal(db) and "high" not in appraisal(db)
        if reason == "match":
            assert len(appraisal(db)["matches"]) < 5 and appraisal(db)["reasons"]
        else:
            assert report(db)["passed"] is False
        if reason == "error":
            assert report(db)["medianError"] > 10
        if reason == "coverage":
            assert report(db)["coverage"] < 80
        if reason == "interval":
            assert report(db)["intervalCoverage"] < 80 and report(db)["medianError"] == 0


@pytest.mark.parametrize(
    "change",
    [
        "parcel",
        "time",
        "location",
        "future",
        "subject_price",
        "unknown",
        "id",
        "nan",
        "state",
        "unmapped",
        "duplicate",
        "outside",
    ],
)
def test_sale_binding(tmp_path, change):
    data, records = samples()
    if change == "parcel":
        records["addr-8"]["parcel"] = "lot-0"
    if change == "time":
        data[7]["sold_on"] = data[8]["sold_on"]
    if change == "location":
        data[6]["lon"] = "144.1"
    if change == "future":
        data[8]["sold_on"] = (TODAY + dt.timedelta(days=1)).isoformat()
    if change == "subject_price":
        data[-1]["price"] = "920000"
    if change == "unknown":
        data[0]["uuid"] = "unregistered"
    if change == "id":
        data[0]["id"] = data[1]["id"]
    if change == "nan":
        data[0]["land_m2"] = "NaN"
    if change == "state":
        data[0]["sal_code"] = "54111"
    if change == "unmapped":
        records["addr-7"]["parcel"] = None
    if change == "outside":
        records["addr-7"]["outside"] = 1
    if change == "duplicate":
        data[8]["uuid"] = "second-7"
    with closing(sqlite3.connect(":memory:")) as db, pytest.raises(ValueError):
        install(db, tmp_path, data, records)


def test_source_consent_and_closed_columns(tmp_path):
    data, _ = samples()
    path, approval = authorise(tmp_path, data)
    assert not sources.transactions(None, None)
    with pytest.raises(ValueError):
        sources.transactions(path, None)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError):
        sources.transactions(path, approval)
    for name in ("Portal", "Shorted", "realestate.com.au", "Domain"):
        with pytest.raises(ValueError):
            sources.transactions(*authorise(tmp_path, data, name))
    bad = {
        "source": "shorted_listing_count",
        "observed_listings": 3,
        "sal_code": "21755",
        "snapshot_date": "2025-08-01",
    }
    assert sources.check_row(bad) == bad
    for record in (
        bad | {"raw_sales": []},
        bad | {"observed_listings": 2},
        bad | {"source": "vg_nsw"},
        bad | {"source": "portal_valuation"},
    ):
        with pytest.raises(ValueError):
            sources.check_row(record)
    with pytest.raises(ValueError):
        sources.parse('{"a":0,"a":1}')
    with pytest.raises(ValueError):
        sources.parse('{"a":NaN}')
    with pytest.raises(ValueError):
        evidence.validate_layer("planning", {"licence": "CC-BY", "heritageSharePct": 110})
    with pytest.raises(ValueError):
        evidence.validate_layer("amenities", {"gpCount": 1})
    assert geometry.aliases("Mount Example (Vic.)") == [
        "Mount Example",
        "Mount Example (Vic.)",
        "Mt Example",
    ]


def test_failed_activation_preserves_pointer(tmp_path):
    # A digest mismatch and a structurally invalid DB are independent failures.
    current = {"active": "a" * 64, "previous": "b" * 64}
    (tmp_path / "current.json").write_text(json.dumps(current))
    with pytest.raises(ValueError):
        release.file_for(tmp_path, "../current")
    file = release.file_for(tmp_path, current["previous"])
    file.parent.mkdir()
    file.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        release.publish(tmp_path, current["previous"], True)
    assert release.pointer(tmp_path) == current
    version = hashlib.sha256(b"").hexdigest()
    release.file_for(tmp_path, version).touch()
    with pytest.raises(ValueError, match="Unsupported"):
        release.verify(tmp_path, version)
    assert release.pointer(tmp_path) == current
    with release.writer(tmp_path), pytest.raises(BlockingIOError), release.writer(tmp_path):
        pytest.fail("concurrent writer entered")
