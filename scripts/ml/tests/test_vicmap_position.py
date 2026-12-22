"""Synthetic survey marks. Do not read a local property or fetch public data."""

import hashlib
import json

import pytest
from scripts.ml import vicmap_position as position


def feature(**overrides):
    fields = {
        "ufi": 93, "mark_id": 70, "number": "123456789", "nine_figure_no": "012345678",
        "name": "TEST   PM 1", "status": "OK", "scn_gda": "YES",
        "gda2020_technique": "ADJUSTED", "gda2020_uncertainty": "0.017",
        "mga2020_easting": 351420.363, "mga2020_northing": 5816042.687, "mga2020_zone": 55,
        "gda2020_published_date": "2020-01-01Z",
        "symbol": "SST", "adj_ahd": "NO",
        "ahd_height": "112.4", "ahd_technique": "GPS", "v_order": None, "ahd_source": "SGV     ",
        "ground_to_mark_offset_m": None, "v_uncertainty": None, **overrides,
    }
    return {"id": "smes_full.93", "geometry": {"type": "Point", "coordinates": [145.312533, -37.790922]},
            "properties": fields}


def test_use_adjusted_grid_and_preserve_unknown_offsets():
    mark = position.record(feature())
    assert mark["lat"] == pytest.approx(-37.790908965, abs=1e-9)
    assert mark["lon"] == pytest.approx(145.312538941, abs=1e-9)
    assert mark["number"] == "012345678" and mark["name"] == "TEST PM 1" and mark["heightSource"] == "SGV"
    assert mark["heightAhdM"] == 112.4 and mark["smesSymbol"] == "SST"
    assert not {"verticalUncertaintyM", "heightOrder", "groundToMarkM", "heightDate"}.intersection(mark)
    for signed in ("-.240", "0.000", "+0.050"):
        other = position.record(feature(ground_to_mark_offset_m=signed, v_uncertainty="0.013"))
        assert other["groundToMarkM"] == float(signed) and other["heightAhdM"] == 112.4
        assert other["verticalUncertaintyM"] == .013


@pytest.mark.parametrize(("symbol", "adjusted"), [("ASCT", "YES"), ("SCT", "NO"), ("SST", "NO")])
def test_height_status_is_independent_of_horizontal_adjustment(symbol, adjusted):
    mark = position.record(feature(symbol=symbol, adj_ahd=adjusted, ahd_technique="UNKNOWN"))
    assert mark["smesSymbol"] == symbol
    assert mark["heightTechnique"] == "UNKNOWN"


@pytest.mark.parametrize("overrides", [
    {"status": "DESTROYED"}, {"status": "NOT USED"}, {"scn_gda": "NO"}, {"ahd_height": None},
    {"gda2020_technique": "PLOT"}, {"gda2020_uncertainty": None}, {"gda2020_uncertainty": "0.101"},
])
def test_outside_selection(overrides):
    assert position.record(feature(**overrides)) is None


@pytest.mark.parametrize("overrides", [
    {"symbol": "ST"}, {"symbol": None}, {"symbol": "ASCT"}, {"adj_ahd": "YES"},
    {"mga2020_zone": 54}, {"mga2020_easting": 350000}, {"ahd_height": "NaN"},
    {"nine_figure_no": "123"}, {"ahd_published_date": "not a date"}, {"ground_to_mark_offset_m": "inf"},
])
def test_bad_evidence(overrides):
    with pytest.raises(ValueError):
        position.record(feature(**overrides))


def test_decline_ambiguous_or_missing_release(tmp_path, monkeypatch):
    output = tmp_path / "marks.json"
    rows = [feature()]
    monkeypatch.setattr(position, "feature_pages", lambda *_: (rows, [{"count": 1}]))
    position.build(tmp_path, output)
    raw = output.read_bytes()
    assert len(json.loads(raw)["marks"]) == 1
    assert output.with_suffix(".sha256").read_text() == hashlib.sha256(raw).hexdigest()
    rows.append(feature(ufi=99))
    with pytest.raises(ValueError):
        position.build(tmp_path, output)
    rows.clear()
    with pytest.raises(ValueError):
        position.build(tmp_path, output)
    assert output.read_bytes() == raw
