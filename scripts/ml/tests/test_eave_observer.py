"""Eave diagnostics must never change inference or confuse a peak with a drawn edge."""

import numpy as np
import pytest
from scripts.ml import roof_eave_observer as events
from scripts.ml.training import judge_whole_eaves as scoring
from scripts.ml.training import project_roof_decoder as run
from scripts.ml.training.judge_eave_observer import classify, signed_match
from scripts.ml.training.shift_eave_observer import apply, shift_vote
from shapely import Polygon, box
from shapely.affinity import translate


def signals(roof, centres, g=0.1):
    z = np.full((len(centres), 71), -50, dtype="f")
    z[np.arange(len(z)), 35 + np.array(centres)] = 1
    pair = run.displacement(z, g, roof)
    return pair, events.observe(roof, g, z, pair, run.s.RADIUS)


def test_exact_peak_and_rejected_gate():
    roof = box(50, 50, 130, 130)
    pair, trace = signals(roof, [7, 0, -7, 22])
    assert [e["state"] for e in trace] == ["eligible", "stable", "eligible", "limit"]
    assert np.allclose(pair[0], [0.7, 0, -0.7, 0])
    assert all(abs(sum(e["curve"]) - 1) < 1e-4 for e in trace)
    for f, status in [(0, "drawn"), (1.01, "no_vote")]:
        result = run.apply(roof, (210, 210), 0.1, pair, f)
        report = events.explain(roof, 0.1, pair, f, (210, 210), result)
        assert report["reason"] == status
        assert result.equals_exact(roof, 1e-7) == (f > 1)
    with pytest.raises(ValueError, match="Different corners"):
        events.geometry(roof, 0.1, pair[0], (210, 210), roof)


def test_bad_observations():
    roof = box(10, 10, 50, 50)
    for z in [
        np.full((4, 71), np.nan),
        np.zeros((4, 45 - 2)),
        np.zeros((3, 71)),
        np.zeros((4, 48)),
    ]:
        with pytest.raises(ValueError):
            events.observe(roof, 0.1, z, (None, None), 22)
    with pytest.raises(ValueError, match="drift"):
        events.observe(roof, 0.1, np.zeros((4, 71)), (np.ones(4), np.ones(4)), 22)


@pytest.mark.parametrize(
    "roof,why",
    [
        (Polygon([(20, 20), (80, 20), (110, 23), (110, 100), (20, 100)]), "angle"),
        (box(10, 10, 120, 120) - box(20, 20, 45, 45), "holes"),
        (box(0, 0, 80, 80), "frame"),
        (box(30, 30, 50, 50), "area"),
    ],
)
def test_geometry_reason(roof, why):
    movement = np.ones(len(roof.exterior.coords) - 1) * 0.65
    q = run.s.intersect(roof, 0.1, movement, (180, 180))
    assert events.geometry(roof, 0.1, movement, (180, 180), q)["reason"] == why


def test_classify_alternative_and_geometry():
    vote = dict(offset=-0.8, state="eligible", alternative=0.8)
    target = dict(need=0.8, ends=[0.7, 0.9])
    assert classify(vote, target, "drawn", 0) == "runner_up"
    vote["offset"] = 0.75
    assert classify(vote, target, "angle", 0) == "geometry"
    assert classify(vote, target, "drawn", 0) == "cutoff"
    assert classify(vote, target, "drawn", 0.75) == "used"
    assert classify(vote, None, "drawn", 0) == "no_pair"


def test_one_to_one_and_sign_even_when_ring_reversed():
    roof = box(45, 30, 80, 120)
    ref = translate(roof, 8, -2)
    m = signed_match(roof, ref.reverse(), 0.1)
    normals = events.spans(roof)[2]
    assert len(m) == len(set(v["ref"] for v in m.values())) == 4
    assert np.allclose([m[i]["need"] for i in range(4)], normals @ [0.8, -0.2])
    assert not signed_match(roof, box(42, 40, 48, 48), 0.1)


def test_agreement_requires_direction_and_distance():
    a = np.array([0.2, 0.45, -0.25, 0.3])
    b = np.array([-0.2, 0.71, -0.2, 0.32])
    q = np.array([0.8, 0.4, 0.6, 0.9])
    d, w = events.consensus((a, q), (b, 1 - q), 0.1)
    assert np.allclose(d, [0, 0, -0.25, 0.3])
    assert np.allclose(w, [0.2, 0.4, 0.4, 0.1])


def test_common_shift_requires_opposing_edges():
    roof = box(30, 40, 70, 80)
    _, data = signals(roof, [6, 4, -6, -4])
    v = shift_vote(data, data)
    assert np.allclose(v["motion"], [0.6, 0.4])
    q, why = apply(roof, (105, 105), 0.1, v, 0.7)
    assert why == "shift" and q.equals_exact(translate(roof, 6, 4), 1e-6)
    assert apply(roof, (72, 82), 0.1, v, 0.7)[1] == "frame"
    _, outward = signals(roof, [6, 4, 6, 4])
    assert shift_vote(outward, outward) is None
    assert shift_vote(data, outward) is None
    assert apply(roof, (100, 100), 0.1, v, 1.01)[1] == "support"


def test_archived_metrics_and_control_denominator():
    roof = box(20, 20, 100, 80)
    base = scoring.measure(roof, roof, roof, 0.1)
    assert base["iou"] == 1 and base["maxM"] == 0 and not base["falseAdd"]
    shifted = scoring.measure(roof, translate(roof, 5, 0), roof, 0.1)
    assert shifted["maxM"] > 0.35 and shifted["falseCut"] and shifted["falseAdd"]


def test_wrong_source_and_output_collision(tmp_path):
    from scripts.ml.training.inspect_eave_observer import inspect

    src = tmp_path / "sample.png"
    src.write_bytes(b"wrong capture")
    locator = tmp_path / "locator.json"
    locator.write_text('{"sha256":"different"}')
    dest = tmp_path / "decision.json"
    with pytest.raises(ValueError, match="another image"):
        inspect(src, locator, dest)
    assert not dest.exists()
    dest.write_text("retained")
    with pytest.raises(FileExistsError):
        inspect(src, locator, dest)
    assert dest.read_text() == "retained"
