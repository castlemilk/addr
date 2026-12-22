import datetime as dt

import pytest
from scripts.ml import station_wind as met


def test_checked_wind_pairs():
    assert met.wind("360,1,N,0001,1") == (0, 1)
    assert met.wind("001,1,N,0900,1") == (1, 900)
    assert met.wind("999,9,C,0000,1") == (None, 0)
    for value in (
        "000,1,N,0001,1", "249,1,N,0000,1", "999,9,9,9999,9", "001,1,N,0901,1",
        "999,9,C,0000,2", "999,9,V,0026,1", "018,2,N,0054,1", "361,1,N,0011,1", "bad",
    ):
        assert met.wind(value) == (None, None)


def test_checked_air_temperature():
    assert met.temperature("-0025,1") == -25
    assert met.temperature("+0000,1") == 0
    assert met.temperature("+0398,1") == 398
    for value in ("+9999,9", "+9999,1", "+0230,2", "-0001,9", "+1250,1", "+14.5,1", ""):
        assert met.temperature(value) is None


def test_local_dates_and_folds():
    assert met.SLOTS == 43848 and met.START == dt.datetime(2019, 12, 31, 13, tzinfo=dt.UTC)
    assert (met.END - met.HOUR).astimezone(met.LOCAL).isoformat() == "2024-12-31T23:00:00+11:00"
    # The two 2 am slots in April have distinct UTC offsets. October skips 2 am.
    hours = [dt.datetime(2024, 4, 6, h, tzinfo=dt.UTC).astimezone(met.LOCAL) for h in (15, 16)]
    assert [t.hour for t in hours] == [2, 2] and hours[0].utcoffset() != hours[1].utcoffset()
    assert [dt.datetime(2024, 10, 5, h, tzinfo=dt.UTC).astimezone(met.LOCAL).hour for h in (15, 16)] == [1, 3]


def test_station_identity_and_first_day():
    station = "94872099999"
    header = "STATION,DATE,NAME,REPORT_TYPE,LATITUDE,LONGITUDE,ELEVATION,WND,TMP\n"

    def row(hour):
        return (f'{station},2019-12-31T{hour:02}:00:00,"FERNY CREEK, AS",FM-12,-37.867,145.333,561,'
                '"123,1,N,0020,1","+0312,1"\n')

    observations = {}
    first = row(0).replace("12-31", "01-01")
    assert met.index_rows((header + first + row(13)).encode(), station, 2019, observations) == (-37.867, 145.333, 561)
    assert observations[met.START] == (123, 20, 312)
    assert met.START + met.HOUR not in observations
    for change in (
        first, row(13), "", first + row(13).replace(station, "95867099999"),
        first + row(13) + row(13), first + row(14) + row(13),
        first + row(14).replace("14:00", "14:15"), first + row(13) + row(14).replace("561", "512.9"),
        first + row(13).replace("FM-12", "FM-15"), first + row(13).replace("145.333", "nan"),
    ):
        with pytest.raises(ValueError):
            met.index_rows((header + change).encode(), station, 2019, {})


def test_distinct_weather_windows_do_not_change_the_rose():
    periods, times = met.gauge_calendar()
    assert periods == [
        {"first": "2011-02-01", "last": "2011-02-28", "offset": 0},
        {"first": "2020-01-01", "last": "2025-08-24", "offset": 673},
    ]
    assert len(times) == len(set(times)) == 50186
    assert times[0] == dt.datetime(2011, 1, 30, 23, tzinfo=dt.UTC)
    assert times[672] == dt.datetime(2011, 2, 27, 23, tzinfo=dt.UTC)
    assert times[673] == dt.datetime(2019, 12, 30, 23, tzinfo=dt.UTC)
    assert times[-1] == dt.datetime(2025, 8, 23, 23, tzinfo=dt.UTC)
    assert sum(met.START <= t < met.END for t in times) == met.SLOTS


def test_ferny_creek_station_opened_after_the_2011_gauge_window():
    site = met.recording_site("94872099999", (-37.867, 145.333, 561))
    assert site["location"]["bureauId"] == "086266"
    assert site["elevationM"] == 512.9 and not site["location"]["inferred"]
    old, = site["history"]
    assert old["location"]["inferred"] and old["location"]["bureauId"] == "086372"
    assert old["name"] == "Dunns Hill" and old["elevationM"] == 561
    assert old["lat"] != site["lat"] and old["lon"] != site["lon"]


def test_missing_files_need_explicit_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        met.read_source(None, tmp_path / "example.csv", "https://example.invalid", False)
