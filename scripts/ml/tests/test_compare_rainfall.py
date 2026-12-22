"""The comparison stations never feed the site's model or station selection."""

from scripts.ml import compare_rainfall as check
from scripts.ml import rainfall


def reading(peak, value, status="checked"):
    amounts = [0.0] * 24
    amounts[peak-1] = value
    return {"status": status, "amounts": amounts if status == "checked" else [], "totalMm": value}


def station(key, lon, *observations):
    dates = ["2022-10-23", "2022-10-24", "2022-10-28", "2022-10-29", "2022-10-30", "2022-10-31"]
    return dict(id=key, name=key, lon=lon, lat=-37.79, days=dict(zip(dates, observations, strict=True)))


def test_gauges_and_examples_stay_separate():
    assert set(check.REFERENCE).isdisjoint(rainfall.GAUGES)
    assert len(dict(check.sources())) == 3*(1+2*4)
    assert all(name.split("-")[0] in check.REFERENCE and url.startswith(rainfall.HOST) for name, url in check.sources())


def test_pair_same_dates_without_filling_gaps_or_switching_to_a_better_covered_gauge():
    wet, dry, suspect = reading(4, 12), reading(4, 0), reading(4, 10, "quality")
    # A tied peak can contribute a daily depth but has no unique peak hour.
    tie = reading(1, 10)
    tie["amounts"][:2] = [5, 5]
    reference = station("ref", 145.31, wet, wet, wet, tie, dry, wet)
    near = station("near", 145.316, reading(2, 9.4), dry, dry, wet, wet, suspect)
    far = station("far", 145.328, wet, wet, wet, wet, wet, wet)
    result = check.compare(reference, [far, near])
    assert result["nearest"] == "near"
    assert result["counts"] == {"example": 2, "both": 3, "onlyReference": 1}
    assert [r["peakDifferenceHours"] for r in result["pairs"]] == [-2, None, None]
    assert result["all"]["maxAbsoluteMm"] == 12
    assert result["all"]["medianAbsoluteMm"] == 2.6
    assert result["atLeast10Mm"]["days"] == 2
    assert result["atLeast10Mm"]["medianAbsoluteMm"] == 2.3
    assert result["atLeast10Mm"]["p90AbsoluteMm"] == 2.6
    assert result["atLeast10Mm"]["biasMm"] == -0.3
    assert result["atLeast10Mm"]["samePeakHour"] == 0


def test_no_matches_gives_no_error_estimate():
    assert check.errors([]) == {"days": 0}
    tied = check.errors([dict(date="2025-02-01", differenceMm=-3, peakDifferenceHours=None)])
    assert tied["uniquePeakPairs"] == 0 and tied["medianAbsoluteHours"] is None
