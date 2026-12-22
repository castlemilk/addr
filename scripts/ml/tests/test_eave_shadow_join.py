"""Guard the comparison, safe fallback, 35 cm boundary measure and shadow retest."""

import json
from pathlib import Path

import numpy as np
import pytest
from scripts.ml import roof_eave_shadow_join as model
from scripts.ml.training import dense_eave_shadow_join as register
from scripts.ml.training import infer_eave_shadow_join as infer
from scripts.ml.training import paired_eave_shadow_join as paired
from scripts.ml.training import train_eave_shadow_join as train
from shapely import Polygon, box

DOC = Path(__file__).resolve().parents[3] / "docs/roof-model-loops/eave-continuity"


def read(name):
    return json.loads((DOC / (name + ".json")).read_text())


def test_shadow_and_raised_step():
    probe = dict(context=0.3, geometry=0.06, drop=0.97)
    assert infer.shadow_decision(probe)
    for key, v in (("context", 0.5), ("geometry", 0.10), ("drop", 0.8)):
        assert not infer.shadow_decision({**probe, key: v})


def test_homogeneous_image_and_bad_seam():
    rgb = np.full((150, 150, 3), 54, np.uint8)
    z = model.context(rgb, 0.1, np.array([[[60, 65], [98, 65]]]))
    assert z.shape == (1, 61) and np.isfinite(z).all() and abs(z[0, 4]) < 1e-6
    for g, lines in [
        (0, [[[1, 2], [2, 3]]]),
        (0.1, [[[1, 2], [1, 2]]]),
        (0.1, [[[1, np.nan], [2, 3]]]),
    ]:
        with pytest.raises(ValueError):
            model.context(rgb, g, lines)


def test_shade_across_both_returns():
    rgb = np.full((160, 170, 3), 178, np.uint8)
    rgb[:70] = 31
    line = np.array([[[40.0, 70.0], [130.0, 70.0]]])
    z = model.context(rgb, 0.1, line)
    assert np.min(z[0, [4, 14, 24]]) > 0.9
    rgb[:70, :39] = 178
    clipped = model.context(rgb, 0.1, line)
    assert clipped[0, 14] < 0.1 and clipped[0, 24] > 0.9


def test_bad_frame_and_existing_partition():
    record = dict(code="probe", sha="img", after=dict(route="split"), probe=dict(x=1))
    assert not infer.seam(None, None, 0.1, record, {})["veto"]
    r = dict(
        code="probe",
        sha="img",
        after=list(box(10, 10, 120, 120).exterior.coords),
        g=0.1,
        frame="local",
        pad=0,
        holes=[],
        route="test",
        levels=dict(route="split"),
    )
    a = infer.perimeter(r, None, None, np.zeros((180, 180, 3), np.uint8))
    assert a["before"] == a["after"] and a["route"] == "preserve repair"


def test_recess_stays_in_original_frame():
    full = box(40, 40, 150, 150)

    def cut(depth):
        return Polygon(
            [(40, 40 + depth), (80, 40 + depth), (80, 40), (150, 40), (150, 150), (40, 150)]
        )

    current = cut(10)
    q, _, _, delta = infer.proposed(current, full, cut(13), 0.1)
    assert delta == pytest.approx(0.30)
    assert q.symmetric_difference(cut(13)).area < 1e-5
    assert q.difference(current).is_empty
    for guide in [None, current, cut(8), cut(20)]:
        assert infer.proposed(current, full, guide, 0.1) is None
    assert infer.proposed(full, full, cut(10), 0.1) is None


def test_review_image_is_independent():
    src = np.random.default_rng(122).integers(0, 255, size=(170, 170, 3), dtype=np.uint8)
    shifted = np.roll(src, (4, -5), axis=(0, 1))
    corners = list(box(42, 42, 130, 130).exterior.coords)
    r = register.register(src, shifted, corners, 0.1)
    assert r["delta"] == [-0.5, 0.4] and r["state"] == "supported"
    assert register.register(src * 0, src * 0, corners, 0.1)["state"] != "supported"


def test_refusal_on_changed_weights(tmp_path, monkeypatch):
    bad = tmp_path / "weights.json"
    info = read("weights")
    info["models"]["geometry"]["sha"] = "invalid"
    bad.write_text(json.dumps(info))
    monkeypatch.setattr(train, "WEIGHTS", bad)
    monkeypatch.setattr(train, "sources", lambda: info["source"])
    with pytest.raises(ValueError, match="Weights mismatch"):
        train.load()
    for stage in (paired.gather, train.examples):
        with pytest.raises(ValueError):
            stage("local")


def test_regression_card():
    data = read("comparison")
    edits, controls = data["metrics"]["edited"], data["metrics"]["accepted"]
    assert (
        edits["won"],
        edits["lost"],
        edits["after"]["falseAdd"],
        edits["after"]["falseCut"],
    ) == (2, 0, 0, 0)
    assert controls["changes"] == 0 and controls["after"]["n"] == 134
    assert {x["code"][3:11] for x in data["changed"]} == {"328E2949", "E137A919"}
    assert data["levels"]["lowLight"]["after"]["found"] == 38
    assert not data["levels"]["lowLight"]["after"]["wrong"]
    assert not data["unknown"] and read("decision")["decision"] == "hold"
    assert read("challenge")["local"]["edited"]["after"]["misses"] == 47
    assert all(
        z["metrics"]["move"]["misses"] == z["worse"]
        for z in read("decision")["translations"].values()
    )
