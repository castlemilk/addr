import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_point_folds as model
from scripts.ml.training.roof_return_judge import Judge
from shapely.geometry import Polygon, box

FIXTURES = Path(__file__).parent / "fixtures/point-folds"
POLICY = json.loads(model.REGISTRATION.read_bytes())["policy"]


def source(uid):
    spec = json.loads((FIXTURES / "cases.json").read_bytes())[uid]
    with np.load(FIXTURES / (uid + ".npz"), allow_pickle=False) as f:
        return Image.fromarray(f["rgb"]), Polygon(spec["roof"]), spec["g"], f["xyz"], spec["base"]


def test_eave_raster_artifact_keeps_the_level_crest_and_both_falling_faces():
    im, roof, g, points, base = source("2110512")
    out = model.apply(base, roof, g, points, im)
    line = next(r for r in out["lines"] if r["id"] == "crest-hip-4")
    fit = model.fit(points, np.array(line["points"]) * g)
    assert line["kind"] == "ridge"
    assert abs(fit.grade) < 0.02 and fit.left > 0.30 and fit.right < -0.30
    assert out["reviewCrests"]["lines"] == base["reviewCrests"]["lines"]


def test_single_crown_removes_only_the_short_mark_and_centres_the_connected_long_ridge():
    im, roof, g, points, base = source("1955783")
    archived = deepcopy(base)
    out = model.apply(base, roof, g, points, im)
    assert archived == base
    assert out["lines"] == base["lines"]
    before = {r["id"]: r for r in base["reviewCrests"]["lines"]}
    after = {r["id"]: r for r in out["reviewCrests"]["lines"]}
    assert set(before) - set(after) == {"height-ridge-88dfdc7235ef"}
    a, b = (np.array(s["wing-ridge-2"]["points"]) * g for s in (before, after))
    assert np.linalg.norm(b[1] - b[0]) == pytest.approx(np.linalg.norm(a[1] - a[0]), abs=0.001)
    assert np.linalg.norm((a - b).mean(axis=0)) == pytest.approx(0.48, abs=0.02)
    assert after["direct-valley-2"]["points"][-1] == after["wing-ridge-2"]["points"][0]
    assert after["direct-valley-2"]["points"][0] == before["direct-valley-2"]["points"][0]


def synthetic(grade, twin=False):
    x, y = np.meshgrid(np.arange(0, 10, 0.087), np.arange(1, 10, 0.091))
    dist = np.minimum(abs(y - 5), abs(y - 6.05)) if twin else abs(y - 5)
    xyz = np.column_stack([x.flat, y.flat, (12 + grade * x - 0.44 * dist).flat])
    line = dict(id="long", kind="ridge", points=[[1, 5], [8, 5]], source="learnedWingRidge")
    small = dict(
        id="short", kind="ridge", points=[[3, 6.05], [5.5, 6.05]], source="heightCheckedRidge"
    )
    return xyz, line, small


def drawing(lines):
    layer = dict(lines=lines, apexes=[])
    return {**layer, "reviewCrests": deepcopy(layer)}


@pytest.mark.parametrize("grade,kind", [(0.02, "ridge"), (0.29, "hip")])
def test_both_the_model_and_the_independent_station_judge_measure_true_grade(grade, kind):
    xyz, line, _ = synthetic(grade)
    labels = Judge(xyz, 1).classify([line["points"]])
    assert labels.tolist() == [1 if kind == "ridge" else 2]
    start = drawing([{**line, "kind": "hip" if kind == "ridge" else "ridge"}])
    result = model.refine(start, box(0, 0, 10, 10), 1, xyz, POLICY)
    assert result["lines"][0]["kind"] == kind
    assert result["lines"][0]["points"] == line["points"]


@pytest.mark.parametrize("twin,expected", [(False, 1), (True, 2)])
def test_only_a_single_supported_crown_loses_its_short_parallel(twin, expected):
    xyz, long, short = synthetic(0.005, twin)
    result = model.refine(drawing([long, short]), box(0, 0, 10, 10), 1, xyz, POLICY)
    assert len(result["lines"]) == expected


def test_missing_points_or_human_marks_and_signed_junctions_are_preserved():
    im, roof, g, xyz, base = source("1955783")
    missing = model.apply(base, roof, g, None, im)
    assert missing["lines"] == base["lines"] and missing["pointEvidence"] == "no_registered_returns"
    for count in (0, 15):
        assert (
            model.apply(base, roof, g, xyz[:count], im)["reviewCrests"]["lines"]
            == base["reviewCrests"]["lines"]
        )
    protected = deepcopy(base)
    for row in protected["reviewCrests"]["lines"]:
        if row["id"] == "direct-valley-2":
            row["source"] = "human"
    wide = model.apply(protected, roof, g, xyz, im)["reviewCrests"]
    assert [e["method"] for e in wide["pointPlaneEdits"]] == ["remove_parallel"]
    for row in protected["reviewCrests"]["lines"]:
        if row["id"] == "height-ridge-88dfdc7235ef":
            row["source"] = "human"
    assert (
        model.apply(protected, roof, g, xyz, im)["reviewCrests"]["lines"]
        == protected["reviewCrests"]["lines"]
    )
