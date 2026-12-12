"""Small deterministic checks. These never touch the source archive or scenes."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest
from PIL import Image
from scripts.ml.tiles import tile_xy_to_lonlat
from scripts.ml.training import check_tree_heights as transfer
from scripts.ml.training import tree_aerial_features as photo
from scripts.ml.training import tree_height_data as data
from scripts.ml.training import tree_heights as heights


def test_only_open_compatible_survey_with_provenance_is_accepted(tmp_path):
    path = tmp_path / "survey.sqlite"
    source = {
        **data.META,
        "attribution": "Vicmap Vegetation",
        "pages": [
            {
                "url": "https://opendata.maps.vic.gov.au/geoserver/wfs?test",
                "sha256": "4" * 64,
                "count": 1,
            }
        ],
    }
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""PRAGMA user_version=1;
          CREATE TABLE tree(ufi,lon,lat,radius,height,x_m,y_m);
          CREATE TABLE provenance(details);
          INSERT INTO tree VALUES ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',145.31,-37.79,3,6,3,3);""")
        db.execute("INSERT INTO provenance VALUES (?)", (json.dumps(source),))
        db.commit()
        assert data.source_rows(path)[1][0][4] == 6
        for change in ({"sourceDates": []}, {"licence": None}, {"attribution": ""}, {"pages": []}):
            db.execute("UPDATE provenance SET details=?", (json.dumps({**source, **change}),))
            db.commit()
            with pytest.raises(ValueError):
                data.source_rows(path)
    with pytest.raises(sqlite3.OperationalError):
        data.source_rows(tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_filters_cells_and_exclusion_radius_are_independent_of_the_target():
    def tree(uid, x, y, r=3, height=7):
        return (uid, *tile_xy_to_lonlat(118442 + x, 80416 + y, 17), r, height, r, r)

    bounds = (145.294, -37.8055, 145.3564, -37.7555)
    rows = [
        tree("self", 0.50, 0.50),
        tree("near", 0.51, 0.51),
        tree("context", 0.56, 0.50, 4),
        tree("far", 0.62, 0.50),
        tree("repeated", 0.70, 0.50),
        tree("twin", 0.70, 0.50),
        tree("edge", 0.05, 0.50),
        tree("old", 0.5, 0.65, 3, 65),
        tree("dense", 0.5, 0.7, None, None),
        tree("east", 7.5, 0.5),
    ]
    parts, rejects = data.examples(rows, bounds)
    assert rejects == {
        "shared_location": 2,
        "unusable_height": 1,
        "dense_or_incompatible": 1,
        "geographic_buffer": 1,
    }
    own = parts["transfer"][0]
    assert own["ufi"] == "self" and own["neighbours"] == 1 and own["sum_r2"] == 16
    assert [r["ufi"] for r in parts["east"]] == ["east"]
    changed = [(*r[:4], 11, *r[5:]) for r in rows]
    again = data.examples(changed, bounds)[0]["transfer"][0]
    assert again == {**own, "height": 11}
    with pytest.raises(ValueError, match="outside"):
        data.examples([tree("wrong", 200, 0.5)], bounds)


def test_changed_or_misassigned_splits_refuse_to_train(tmp_path):
    path = tmp_path / "train.jsonl"
    cell = "z17:118442:80416"
    path.write_bytes(data.encode({"cell": cell, "ufi": "held"}))
    fake = {"splits": {"train": {"n": 1, "cells": [cell], "sha256": data.sha(path)}}}
    with pytest.raises(ValueError, match="geography"):
        data.part(tmp_path, fake, "train")
    path.write_text("changed")
    with pytest.raises(ValueError, match="file changed"):
        data.part(tmp_path, fake, "train")


def sample():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(4500):
        radius = rng.uniform(1.5, 8)
        local = rng.uniform(1, 5)
        count = int(rng.integers(1, 14))
        rows.append(
            {
                "radius": radius,
                "sum_r2": count * local**2,
                "neighbours": count,
                "cell": f"area{i % 20}",
                "height": radius * 1.25 + local + rng.normal(),
            }
        )
    return rows


def test_model_is_monotone_replayable_and_does_not_use_evaluation_heights():
    rows = sample()
    first, scores = heights.select(rows[:3500], rows[3500:])
    second, _ = heights.select(rows[:3500], rows[3500:])
    assert first == second and first["method"] == "local-size"
    assert not first["heightVerified"] and scores["local-size"]["improved"]
    probe = [{"radius": r, "neighbours": 3, "sum_r2": 18} for r in np.linspace(1.6, 7.9, 100)]
    mid, lo, hi = heights.predict(first, probe)
    assert (lo <= mid).all() and (mid <= hi).all()
    for band in (lo, mid, hi):
        assert np.all(np.diff(band) >= 0)
    np.testing.assert_equal(mid, heights.predict(first, [{**r, "height": 42} for r in probe])[0])
    outside = heights.predict(first, [{**probe[0], "radius": 30}])
    assert outside[0][0] == 24 and np.isnan(outside[1]).all()
    assert heights.paired(["one"] * 3, np.ones(3), np.zeros(3)) is None


def test_map_fallback_is_scored_and_bad_inputs_are_refused():
    model = heights.fit(sample(), "local-size")
    row = {
        "inputs": {"radius": 4, "neighbours": 4, "sum_r2": 36},
        "prediction": None,
        "prior": 9,
        "height": 12,
        "others": 4,
        "scale": None,
        "cell": "a",
    }
    assert transfer.score_rows(model, [row])["model"]["mae"] == 3
    with pytest.raises(ValueError, match="scale"):
        transfer.score_rows(model, [{**row, "scale": 0.8}])
    with pytest.raises(ValueError, match="Missing in-range"):
        transfer.score_rows(model, [{**row, "scale": 0.8, "others": 5}])
    wrong = {**row, "scale": 0.8, "others": 5, "prediction": {"height": 20, "low": 17, "high": 21}}
    with pytest.raises(ValueError, match="differ"):
        transfer.score_rows(model, [wrong])


def test_tall_reference_diagnostic_is_separate_from_estimated_height():
    target = np.array([7, 8, 15, 20, 25])
    estimates = {"prior": np.array([7, 15, 14, 18, 23]), "model": np.array([7, 8, 13, 12, 19])}
    result = transfer.height_bands(target, estimates)
    assert [r["n"] for r in result["reference"]] == [1, 1, 1, 2]
    assert result["reference"][-1]["mae"] == {"prior": 2, "model": 7}
    assert result["currentMap"][-1]["n"] == 1
    assert result["currentMap"][-1]["mae"]["model"] == 6


def test_local_archive_checks_pixels_and_stops_at_missing_tiles(tmp_path):
    with closing(sqlite3.connect(tmp_path / "tiles.db")) as db:
        db.executescript("""CREATE TABLE archive_meta(provider,layer,licence);
          INSERT INTO archive_meta VALUES ('vicmap','AERIAL_WM_256','Vicmap Basemaps licence (confirmed test)');
          CREATE TABLE tiles(z,x,y,path,sha256);""")
        for x in (473770, 473771):
            file = tmp_path / photo.LAYER / "19" / str(x) / "321668.png"
            file.parent.mkdir(parents=True)
            Image.new("RGB", (256, 256), (20, 80, 40) if x == 473770 else (90, 50, 30)).save(file)
            db.execute(
                "INSERT INTO tiles VALUES (19,?,321668,?,?)",
                (x, str(file.relative_to(tmp_path)), data.sha(file)),
            )
        db.commit()
    archive = photo.Archive(tmp_path)
    centre = tile_xy_to_lonlat(473771, 321668.5, 19)
    sample = archive.window(*centre)
    assert tuple(sample[32, 32]) == (55, 65, 35)
    assert len(archive.used) == 2 and np.isfinite(photo.describe(sample, 3.5)).all()
    assert archive.window(*tile_xy_to_lonlat(473770, 321668.5, 19)) is None
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        photo.Archive(tmp_path).window(*centre)
