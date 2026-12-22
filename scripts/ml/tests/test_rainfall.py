"""Independent boundary cases for public WaterML ingestion. No network or register."""

import datetime as dt
from xml.etree import ElementTree as ET

import pytest
from scripts.ml import rainfall as r
from scripts.ml import streamflow as flow
from scripts.ml.verify_rainfall import Series, calendar_check
from scripts.ml.verify_streamflow import mean_between

DAY = dt.date(2024, 1, 1)
START = dt.datetime(2023, 12, 31, 9, tzinfo=r.AEST)


def stamp(seconds):
    return START + dt.timedelta(seconds=seconds)


def xml(samples, key="total"):
    variable, procedure, unit = r.SERIES[key]
    kind = {
        "total": "ConstPrec", "rain": "Discontinuous", "level": "Continuous",
        "discharge": "Continuous", "hourly": "ConstSucc", "daily": "ConstPrec",
    }[key]

    def flag(q):
        return f'<qualifier x:href="{r.IDENTIFIER}/qualifiers/{q}" x:title="{q}"/>' if q is not None else ""

    rows = "".join(
        f'<MeasurementTVP><time>{date.isoformat()}</time><value>{value if value is not None else ""}</value>'
        f'<metadata>{flag(quality)}</metadata></MeasurementTVP>' for date, value, quality in samples
    )
    return f"""<water xmlns:x="http://www.w3.org/1999/xlink" xmlns="http://www.opengis.net/waterml/2.0">
      <procedure x:href="{r.IDENTIFIER}/tstypes/{procedure}"/>
      <featureOfInterest x:href="{r.IDENTIFIER}/stations/229249A"/>
      <observedProperty x:href="{r.IDENTIFIER}/parameters/{variable}"/>
      <MeasurementTimeseries>
        <defaultPointMetadata><uom code="{unit}"/>{flag(10)}<interpolationType x:href="types/{kind}"/></defaultPointMetadata>
        {rows}
      </MeasurementTimeseries>
    </water>"""


@pytest.mark.parametrize("seconds,day,hour,elapsed", [
    (0, -1, 23, 86400), (1, 0, 0, 1), (3600, 0, 0, 3600), (3601, 0, 1, 3601),
    (54000, 0, 14, 54000), (86400, 0, 23, 86400), (86401, 1, 0, 1),
])
def test_fixed_aest_end_boundaries(seconds, day, hour, elapsed):
    assert r.interval(stamp(seconds)) == (DAY + day * r.DAY, hour, elapsed)


def test_sources_use_public_ids_only_and_replay_is_independent_of_a_site():
    sources = dict(r.source_files())
    assert len(sources) == 4 * (1 + 6 * 4)
    for name, url in sources.items():
        assert url.startswith("https://www.bom.gov.au/waterdata/services?") and name.split("-")[0] in url
        assert "address" not in url.lower()


def test_decode_default_overrides_and_unknown_values():
    samples = [(stamp(0), 0, None), (stamp(86400), 0.4, 140), (stamp(172800), None, -1)]
    decoded = list(r.points(ET.fromstring(xml(samples)), "229249A", "total"))
    assert decoded == [(START, 0, 10), *samples[1:]]


@pytest.mark.parametrize("old,new", [
    ('code="mm"', 'code="m"'), ("+10:00", "+11:00"), ("09:00:00", "00:00:00"),
    ("09:00:00", "09:00:00.5"), ("ConstPrec", "ConstSucc"), ("229249A", "229690A"),
    ("DailyTot09", "DailyMax"), ('title="10"', 'title="140"'), (">0.2<", ">NaN<"),
    ('<value>0.2</value>', ''), ("<procedure ", "<invalid "),
])
def test_reject_wrong_metadata_or_malformed_readings(old, new):
    source = xml([(START, 0.2, 10)])
    assert old in source
    with pytest.raises(ValueError):
        list(r.points(ET.fromstring(source.replace(old, new)), "229249A", "total"))


@pytest.mark.parametrize("series,change", [
    ("daily", ("09:00:00", "00:00:00")), ("hourly", ("09:00:00", "09:00:01")),
    ("hourly", ("ConstSucc", "ConstPrec")), ("daily", ("ConstPrec", "ConstSucc")),
    ("hourly", ("cumec", "mm")), ("discharge", ("Continuous", "Discontinuous")),
])
def test_reject_inconsistent_flow(series, change):
    source = xml([(START, 1, 10)], series)
    assert change[0] in source
    with pytest.raises(ValueError):
        list(r.points(ET.fromstring(source.replace(*change)), "229249A", series))


def test_flow_hour_starts_at_waterml_stamp_and_daily_mean_ends_at_nine():
    # Constant gradient. The hour spanning midnight is still in the same reporting day.
    raw = [(stamp(0), 0, 10), (stamp(86400), 24, 10), (stamp(90000), 100, 10)]
    hourly = [(stamp(i*3600), i+0.5, 10) for i in range(24)] + [(stamp(86400), 200, 110)]
    totals = [(START, 50, 10), (stamp(86400), 12, 10)]
    row = flow.days(DAY, DAY, raw, hourly, totals)[DAY.isoformat()]
    assert row["checkedHours"] == 24 and row["meanM3s"] == 12
    assert [h["meanM3s"] for h in row["hours"]] == [i + 0.5 for i in range(24)]
    assert row["status"] == "checked"
    hourly.pop(14)
    row = flow.days(DAY, DAY, raw, hourly, totals)[DAY.isoformat()]
    assert row["hours"][14] == {"quality": None, "status": "missing", "meanM3s": None}
    assert row["hours"][15]["meanM3s"] == 15.5
    assert row["status"] == "incomplete" and row["meanM3s"] is None and row["checkedHours"] == 23


@pytest.mark.parametrize("value,code,reference,status", [
    (0, 10, 0, "checked"), (1.001, 10, 1, "checked"), (1.0011, 10, 1, "mismatch"),
    (None, -1, 5, "missing"), (6, 110, 6, "quality"), (4, 10, None, "incomplete"),
    (-1, 10, -1, "quality"), (1, None, 1, "quality"),
])
def test_flow_never_fills_held_hours(value, code, reference, status):
    result = flow.compare((value, code), reference)
    assert result["status"] == status and result["quality"] == code
    assert result["meanM3s"] == (value if status == "checked" else None)


@pytest.mark.parametrize("value,code", [(2, 10), (2, 210), (None, -1)])
def test_flow_crosses_hour_without_bridging_missing_or_flagged_samples(value, code):
    raw = [(stamp(-1800), 0, 10), (stamp(1800), value, code), (stamp(5400), 4, 10), (stamp(10800), 4, 10)]
    check = flow.integrate(raw)
    independent = Series(ET.fromstring(xml(raw, "discharge")))
    for i, expected in enumerate([1, 2, 3.75, 4, None]):
        start = stamp((i-1)*3600)
        if i == 0 or (code != 10 and i in (1, 2)):
            expected = None
        assert check.get(start) == expected
        assert mean_between(independent, int(start.timestamp())) == expected


def test_discontinuity_marks_a_gap_only():
    def marked(value):
        text = xml([(START, value, -1)], "level")
        return ET.fromstring(text.replace("<metadata>", '<metadata><interpolationType x:href="types/Discontinuous"/>'))

    assert list(r.points(marked(None), "229249A", "level")) == [(START, None, -1)]
    with pytest.raises(ValueError, match="Invalid measurement"):
        list(r.points(marked(1), "229249A", "level"))


def test_reject_duplicate_reading_times():
    row = [(START, 0, 10)]
    with pytest.raises(ValueError, match="unordered"):
        list(r.points(ET.fromstring(xml(row + row)), "229249A", "total"))


@pytest.mark.parametrize("daily,readings,status", [
    ((None, -1), [], "missing"), ((0, 130), [], "quality"), ((0, 10), [], "incomplete"),
    ((0, 10), [(0, 0, 10)], "checked"), ((1, 10), [(0, -1, 10)], "incomplete"),
    ((1, 10), [(0, 1, 10), (1, 0, 140)], "incomplete"), ((1, 10), [(0, None, 10)], "incomplete"),
    ((1, 10), [(0, 1.1, 10)], "mismatch"), ((0.3, 10), [(0, 0.1, 10), (0, 0.2, 10)], "checked"),
])
def test_unknown_is_never_zero(daily, readings, status):
    item = r.rain_day(daily, readings)
    assert item["status"] == status
    assert len(item["amounts"]) == (24 if status == "checked" else 0)


def test_boundaries_earliest_level_tie_and_no_fill():
    data = r.daily_records(DAY, DAY, [(stamp(86400), 5, 10)],
                           [(START, 3, 10), (stamp(1), 3, 10), (stamp(86400), 2, 10), (stamp(86401), 5, 10)],
                           [(stamp(1), 1, 10), (stamp(2), 9, 90), (stamp(60), 1, 10),
                            (stamp(3600), 0.8, 10), (stamp(3601), None, 10), (stamp(86400), 4, 10)])
    day = data[DAY.isoformat()]
    assert day["amounts"] == [3] + [0]*22 + [2]
    assert day["levels"] == [[1, 1, 3]] + [None]*22 + [[86400, 4, 1]]
    assert day["omitted"] == 2


@pytest.mark.parametrize("a,b,quality,expected", [
    (5, 55, 10, "review"), (5.1, 55, 10, "checked"), (6, 60, 10, "checked"), (2, 90, 140, "checked"),
])
def test_screen_requires_three_checked_neighbours(a, b, quality, expected):
    stations = [{"days": {"date": r.rain_day((v, q), [(0, v, q)])}} for v, q in
                [(a, 10), (b, 10), (110, 10), (113, quality)]]
    r.check_neighbours(stations)
    assert stations[0]["days"]["date"]["status"] == expected
    assert stations[0]["days"]["date"]["totalMm"] == a


def test_daily_maximum_check_does_not_add_observations():
    level = Series(ET.fromstring(xml([(stamp(-60), 4, 10), (stamp(60), 2, 10),
                                     (stamp(3600), 0.2, 10), (stamp(86500), 0.1, 10)], "level")))
    start = int(START.timestamp())
    counts = {"boundary": 0}
    calendar_check(level, start, (start, 3, 10), counts)
    assert counts["boundary"] == 1
    assert max(x[1] for x in level.between(start, start+86400)) == 2
