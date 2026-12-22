"""Exact names, separate titles, safe candidates, complete acquisition and single-frame canopy."""

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest
from scripts.ml import explore_index, stage_local_register
from scripts.ml import (
    property_register as reg,
)
from scripts.ml import (
    property_register_canopy as canopy,
)
from scripts.ml import (
    property_register_sources as sources,
)
from shapely.geometry import Point, box, mapping


def properties(tmp_path, rows):
    features = []
    for n, (title, road, geom, unit) in enumerate(rows, 1):
        props = {
            "OBJECTID": n,
            "prop_pfi": title,
            "prop_status": "A",
            "propv_z_level": "G",
            "add_pfi": str(n),
            "add_property_pfi": title,
            "add_num_road_address": road,
            "add_ezi_address": road + " TOWN 3000",
            "add_postcode": "3000",
            "add_locality_name": "TOWN",
        }
        if unit:
            props.update(add_blg_unit_type="UNIT", add_blg_unit_id_1=unit)
        features.append({"properties": props, "geometry": mapping(geom)})
    data = {
        "source": "vic-property",
        "features": features,
        "fetched_at": "2026-11-20T00:00:00Z",
        "count": len(rows),
        "bounds": [0, 0, 30, 30],
        "complete": True,
    }
    with gzip.open(tmp_path / "vic-property-tests.json.gz", "wt") as f:
        json.dump(data, f)
    db = sqlite3.connect(":memory:")
    db.executescript(reg.SCHEMA + canopy.SCHEMA)
    return db, reg.Properties(db, tmp_path, tmp_path)


def assessment(db, props, foot, unit="", number="2", point=None, pins=1, area=None):
    point = Point(4, 4) if point is None else point
    db.execute("INSERT OR IGNORE INTO footprint VALUES ('building','{}',NULL)")
    links = reg.intersections(db, props, [foot], ["building"])
    name = reg.address_key("VIC", "3000", "TOWN", "WEST ROAD", number, unit)
    return reg.assess(
        props,
        links,
        name,
        Point(4, 4) if point is None else point,
        pins,
        True,
        [],
        box(0, 0, 30, 30) if area is None else area,
    )[0]


@pytest.mark.parametrize(
    "road,expected",
    [
        ("WEST ROAD", "one_building_candidate"),
        ("9 WEST ROAD", "boundary_review"),
        ("EAST ROAD", "boundary_review"),
    ],
)
def test_parent_context_requires_same_street_and_no_competing_number(tmp_path, road, expected):
    db, props = properties(
        tmp_path,
        [("A", "2 WEST ROAD", box(2, 2, 8, 8), None), ("B", road, box(1, 1, 11, 11), None)],
    )
    assert assessment(db, props, box(3, 3, 7, 7)) == expected


def test_separate_unit_and_matching_parent_and_clipped_extent(tmp_path):
    db, props = properties(
        tmp_path,
        [("U", "3/2 WEST ROAD", box(2, 2, 8, 8), 3), ("P", "2 WEST ROAD", box(1, 1, 12, 12), None)],
    )
    assert (
        assessment(db, props, box(3, 3, 7, 7), "UNIT 3", area=box(3, 3, 7, 7))
        == "incomplete_building_coverage"
    )


def test_coincident_titles_and_wrong_side_of_boundary(tmp_path):
    g = box(2, 2, 8, 8)
    db, props = properties(tmp_path, [("U", "1/2 WEST ROAD", g, 1), ("V", "2/2 WEST ROAD", g, 2)])
    assert assessment(db, props, g, "UNIT 1") == "shared_site"
    key = reg.address_key("VIC", "3000", "TOWN", "WEST ROAD", "2", "UNIT 2")
    assert (
        reg.assess(props, {0: []}, key, Point(10, 10), 1, True, [], box(0, 0, 30, 30))[0]
        == "address_point_outside"
    )
    assert props.surface_of["VIC:U"] == props.surface_of["VIC:V"]


@pytest.mark.parametrize("east,complete", [(4.02, True), (4.25, False)])
def test_shared_lot_beyond_pin_window(tmp_path, monkeypatch, east, complete):
    """Two pins share a lot. The building lies outside both original pin windows."""
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / reg.DEFAULT_DIR
    folder.mkdir(parents=True)
    lot = box(3.999, 3.999, east, 4.02).difference(box(4.005, 4.003, 4.009, 4.009))
    db, _ = properties(folder, [("A", "2 WEST ROAD", lot, None), ("B", "4 WEST ROAD", lot, None)])
    db.close()
    with closing(sqlite3.connect("data/australia_geo.db")) as geo, geo:
        geo.execute("CREATE TABLE addresses(id,uuid,full_address,lat,lon,state,postcode,suburb,street,number,unit)")
        for number in ("2", "4"):
            geo.execute(
                "INSERT INTO addresses VALUES (?,?,?,4,4,'VIC','3000','TOWN','WEST ROAD',?,'')",
                (int(number), "pin-" + number, number + " WEST ROAD", number),
            )
    tile = reg.quadkey(4, 4, 9)
    assert (reg.quadkey(east, 4, 9) == tile) == complete
    manifest = tmp_path / "data/elevation/raw/ms-buildings/tiles.csv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(f"Location,QuadKey,UploadDate,Url\nAustralia,{tile},2026-02-23,local\n")
    with gzip.open(folder / f"ms-{tile}.geojsonl.gz", "wt") as stream:
        stream.write(json.dumps({"geometry": mapping(box(4.01, 4.01, 4.015, 4.015))}) + "\n")
        # Inside the bounding box, but wholly within a hole in the lot.
        stream.write(json.dumps({"geometry": mapping(box(4.006, 4.004, 4.008, 4.008))}) + "\n")
    reg.build(tmp_path, reg.DEST)
    with closing(sqlite3.connect(reg.DEST)) as db:
        assert db.execute("SELECT count(*) FROM footprint").fetchone()[0] == 1
        assert db.execute("SELECT status,footprint_count,footprint_coverage FROM record").fetchall() == [
            ("shared_site", 1, int(complete))
        ] * 2
    explore_index.build(explore_index.INDEX, False)
    with closing(sqlite3.connect(explore_index.INDEX)) as db:
        for raw, in db.execute("SELECT metrics FROM address"):
            metrics = json.loads(raw)
            assert metrics.get("buildings") == (1 if complete else None)
            assert ("built" in metrics) == complete


def test_staging_failure_leaves_no_partial_release_and_preserves_prior_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    release = tmp_path / "candidate"
    with pytest.raises(sqlite3.OperationalError):  # no address database
        stage_local_register.stage(release)
    assert not release.exists()
    release.mkdir()
    prior = release / "current.sqlite"
    prior.write_bytes(b"previous release")
    with pytest.raises(FileExistsError):
        stage_local_register.stage(release)
    assert prior.read_bytes() == b"previous release"


def test_similar_numbers_in_different_unit_types_and_states_are_distinct():
    p = {
        "stateterritory": "NSW",
        "postcode": 2007,
        "localityname": "ULTIMO",
        "streetname": "KELLY",
        "streettypedescription": "STREET",
        "streetnumber1": "2",
        "complexunitidentifier": "6",
        "ss_unittype": "SHOP",
    }
    key = reg.nsw_address(p)
    assert key == reg.address_key("NSW", "2007", "ULTIMO", "KELLY STREET", "2", "SHOP 6")
    assert key != reg.address_key("NSW", "2007", "ULTIMO", "KELLY STREET", "2", "UNIT 6")
    assert key != reg.address_key("VIC", "2007", "ULTIMO", "KELLY STREET", "2", "SHOP 6")
    assert reg.vic_address({"prop_pfi": "3", "add_property_pfi": "4", "add_pfi": "1"}) is None


def test_same_pin_never_establishes_private_roof_or_fence(tmp_path):
    db, props = properties(tmp_path, [("A", "2 WEST ROAD", box(2, 2, 8, 8), None)])
    assert assessment(db, props, box(3, 3, 7, 7), pins=25) == "shared_site"


def test_incomplete_pagination_preserves_previous_source(tmp_path):
    def fetch(url, params):
        if params.get("returnIdsOnly"):
            return {"objectIds": [1]}
        return {"features": [{"properties": {"OBJECTID": 1}}]}

    path = sources.capture("vic-property", [1, 1, 1.01, 1.01], tmp_path, fetch)
    old = path.read_bytes()

    def interrupted(url, params):
        return {"objectIds": [1, 2]} if params.get("returnIdsOnly") else {"features": []}

    with pytest.raises(ValueError, match="partial"):
        sources.capture("vic-property", [1, 1, 1.01, 1.01], tmp_path, interrupted)
    assert path.read_bytes() == old


def test_expansion_plans_only_missing_state_sources_and_groups_new_addresses():
    rows = [
        ("NSW", 151.194, -33.883, 20),
        ("NSW", 151.195, -33.884, 5),
        ("VIC", 145.31, -37.79, 1),
        ("QLD", 153.0, -27.5, 9),
    ]
    extents = {
        "nsw-property": [[151.18, -33.89, 151.20, -33.87]],
        "vic-property": [[145.3, -37.8, 145.32, -37.78]],
    }
    plan = sources.plan_extents(rows, extents)
    assert plan["unsupported_states"] == {"QLD": 9}
    assert len(plan["areas"]) == 1
    area = plan["areas"][0]
    assert (area["source"], area["address_records"]) == ("nsw-address", 25)
    assert all(box(*area["bounds"]).covers(Point(row[1], row[2])) for row in rows[:2])
    extents["nsw-address"] = [area["bounds"]]
    assert not sources.plan_extents(rows, extents)["areas"]


def test_crowns_choose_one_capture_and_keep_overhang(tmp_path, monkeypatch):
    g = box(2, 2, 8, 8)
    db, props = properties(tmp_path, [("A", "2 WEST ROAD", g, None)])
    db.execute(
        """INSERT INTO record VALUES(1,'uuid','2 WEST ROAD',4,4,'VIC','TOWN','one_building_candidate',1,'["VIC:A"]','[]',1,1)"""
    )
    scans = [
        ("partial", "image1", "sig1", box(0, 0, 5, 5), [("inside", box(3, 3, 5, 5))], 0.1),
        (
            "full",
            "image2",
            "sig2",
            box(0, 0, 9, 9),
            [("inside", box(3, 3, 5, 5)), ("from-next-door", box(7, 7, 10, 10))],
            0.5,
        ),
        ("coarse", "image3", "sig3", box(0, 0, 9, 9), [], 1.0),
    ]
    monkeypatch.setattr(canopy, "registered_scans", lambda root: scans)
    canopy.index_canopy(db, props, tmp_path)
    assert db.execute("SELECT scene,coverage FROM canopy_scan").fetchone() == ("full", 1.0)
    assert dict(db.execute("SELECT object_id,centred FROM canopy_overlap")) == {
        "inside": 1,
        "from-next-door": 0,
    }
    assert dict(db.execute("SELECT scene,crowns FROM canopy_view WHERE coverage=1")) == {
        "full": 2,
        "coarse": 0,
    }
    outside = SimpleNamespace(shapes=[box(8, 8, 12, 12)])
    db.execute("DELETE FROM canopy_overlap")
    db.execute("DELETE FROM canopy_scan")
    db.execute("DELETE FROM canopy_view")
    db.execute("DELETE FROM canopy")
    db.execute("DELETE FROM canopy_scene")
    canopy.index_canopy(db, outside, tmp_path)
    assert 0 < db.execute("SELECT coverage FROM canopy_scan").fetchone()[0] < 1


def test_unscanned_frame_cannot_report_zero_or_block_a_complete_neighbour(tmp_path):
    complete = {"tree": {"status": "complete"}}
    scene = dict(id="empty", objects=[], image_sha256="image", model_signature="model")
    frames = [({**scene, "scans": scans}, box(0, 0, 1, 1), 1) for scans in ([], None, {}, {"tree": []}, complete)]
    frames.append(({**scene, "scans": complete, "objects": None}, box(0, 0, 1, 1), 1))
    assert [(row[0], row[4]) for row in canopy.registered_scans(tmp_path, frames)] == [("empty", [])]


def test_scan_requires_current_scene_signature_and_original_image(tmp_path):
    sid = "test-frame"
    folder = tmp_path / "data/scenes" / sid
    folder.mkdir(parents=True)
    image = b"original image bytes for a controlled registration test"
    digest = hashlib.sha256(image).hexdigest()
    source = folder / f"{digest}.png"
    source.write_bytes(image)
    scene = dict(
        id=sid,
        image_sha256=digest,
        image_width=512,
        image_height=512,
        centroid={"lon": 145.31, "lat": -37.79},
        pixel_to_meters=[[0.1, 0], [0, -0.1], [-25.6, 25.6]],
        objects=[],
        scans={"tree": {"status": "complete"}},
    )
    frame = canopy.geographic({"ring": [[0, 0], [512, 0], [512, 512], [0, 512]]}, scene)
    scene["region"] = {"bounds": list(frame.bounds)}
    scene["model_signature"] = canopy.content_signature(scene)
    path = folder / "latest.json"
    path.write_text(json.dumps(scene))
    assert [row[0] for row in canopy.registered_scans(tmp_path)] == [sid]
    source.write_bytes(b"replaced image")
    assert list(canopy.registered_scans(tmp_path)) == []
    source.write_bytes(image)
    path.write_text(json.dumps({**scene, "image_width": 256}))
    assert list(canopy.registered_scans(tmp_path)) == []
