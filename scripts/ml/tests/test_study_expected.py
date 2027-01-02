"""The private study's expected values stay local, and the checks can't pass without them. All numbers are invented."""

import json

import pytest

from scripts.ml import study_expected as se

STUDY = "a" * 64


def service(study=STUDY):
    site = {"studyM2": 11.04, "commonM2": 7.26, "eitherM2": 15.55, "studyBuildingM2": 0, "planningM2": 11.7}
    totals = {"sites": 90, "studyHits": 9, "both": 4, "eitherM2": 1234.4, "studyBuildingHits": 3, "studyBuildingUnknown": 2}

    def get(endpoint):
        if endpoint == se.SITE:
            return {"release": {"study": study}, "site": site}
        if endpoint == "/sites?limit=1":
            return {"totals": totals}
        sites = {"ground=lotOnly": 5, "minGrade=10": 21, "review=boundary": 1}
        return {"totals": {"sites": next(n for part, n in sites.items() if part in endpoint)}}
    return get


@pytest.fixture
def path(tmp_path, monkeypatch):
    path = tmp_path / "local" / "expected.json"
    monkeypatch.setenv("ADDR_STUDY_EXPECTED", str(path))
    return path


def test_records_and_loads(path):
    assert se.record(service()) == path
    data = se.load(STUDY)
    assert data["site"] == {"studyM2": 11.0, "commonM2": 7.3, "eitherM2": 15.6, "studyBuildingM2": 0}
    assert data["totals"]["eitherM2"] == 1234 and data["selections"] == {"lotOnly": 5, "worked": 21, "boundary": 1}
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(SystemExit, match="already exists"):
        se.record(service())
    se.record(service("b" * 64), replace=True)
    assert se.load("b" * 64)["study"] == "b" * 64


def test_missing_stale_or_partial_values_stop_the_check(path):
    with pytest.raises(SystemExit, match="is missing"):
        se.load(STUDY)
    se.record(service())
    with pytest.raises(SystemExit, match="different flood study"):
        se.load("b" * 64)
    data = json.loads(path.read_text())
    del data["totals"]["both"]
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="incomplete under totals"):
        se.load(STUDY)


def test_standard_build_has_nothing_to_record(path):
    with pytest.raises(SystemExit, match="no flood study"):
        se.record(service(""))
    assert not path.exists()


def test_values_stay_out_of_tracked_folders(monkeypatch):
    monkeypatch.setenv("ADDR_STUDY_EXPECTED", str(se.ROOT / "docs/expected.json"))
    with pytest.raises(SystemExit, match="Keep the study values under data/"):
        se.record(service())
    monkeypatch.delenv("ADDR_STUDY_EXPECTED")
    assert se.location() == se.ROOT / "data/property-register/flood-study-expected.json"
