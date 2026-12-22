import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_fold_junctions as model
from shapely.geometry import Polygon, box

FIXTURES = Path(__file__).parent / "fixtures/fold-junctions"


def case(uid):
    spec = json.loads((FIXTURES / "cases.json").read_bytes())[uid]
    path = FIXTURES / (uid + ".npz")
    assert sha256(path.read_bytes()).hexdigest() == spec["source"]["bundleSha256"]
    with np.load(path, allow_pickle=False) as a:
        return (
            Image.fromarray(a["rgb"]),
            Polygon(spec["roof"], spec["holes"]),
            spec["g"],
            spec["base"],
            a["xyz"],
            Image.fromarray(a["original"]),
        )


def lines(tier):
    return {r["id"]: r for r in tier["lines"]}


def test_alignment_restores_the_cut_end_and_the_three_measured_branches_share_one_vertex():
    im, roof, g, graph, points, source = case("1965267")
    frozen = deepcopy(graph)
    out = model.refine(im, roof, g, graph, points, source)
    assert graph == frozen
    edits = out["reviewCrests"]["junctionEdits"]
    restored = next(
        e
        for e in edits
        if e["method"] == "complete_ridge" and e["lines"][0]["after"]["id"] == "detail-ridge-14"
    )
    assert restored["evidence"]["0"]["reachM"] == pytest.approx(1.05, abs=0.02)
    assert restored["evidence"]["0"]["imageToLaserM"] == pytest.approx([-0.847, 0.661], abs=0.04)
    rows = lines(out["reviewCrests"])
    before = lines(graph["reviewCrests"])
    assert (
        rows["detail-hip-12"]["points"][1]
        == rows["detail-hip-16"]["points"][1]
        == rows["detail-ridge-14"]["points"][1]
    )
    assert rows["detail-hip-12"]["points"][0] == before["detail-hip-12"]["points"][0]
    assert rows["detail-hip-16"]["points"][0] == before["detail-hip-16"]["points"][0]
    assert not any(e["method"] == "join_two_hips" for e in out["junctionEdits"])


def test_a_surveyed_trough_joins_the_ridge_on_the_photographed_seam():
    im, roof, g, graph, points, source = case("1988124")
    review = model.refine(im, roof, g, graph, points, source)["reviewCrests"]
    e = next(e for e in review["junctionEdits"] if e["method"] == "locate_valley_junction")
    valley, ridge = e["lines"]
    assert valley["after"]["id"] == "direct-valley-1" and ridge["after"]["id"] == "crest-ridge-1"
    assert valley["after"]["points"][0] == ridge["after"]["points"][0]
    assert ridge["after"]["points"][1] == ridge["before"]["points"][1]
    assert np.ptp(np.array(valley["after"]["points"])[:, 1]) * g < 0.08
    assert e["evidence"]["valley"]["left"] < -0.18 and e["evidence"]["valley"]["right"] > 0.18


@pytest.mark.parametrize("protected", ["human", "unresolved"])
def test_signed_or_disputed_geometry_cannot_be_relocated_as_a_side_effect(protected):
    im, roof, g, graph, xyz, source = case("1988124")
    tier = graph["reviewCrests"]
    target = lines(tier)["direct-valley-1"]
    if protected == "human":
        target["source"] = "human"
    else:
        tier["parallelChecks"].append({"lines": ["direct-valley-1", "crest-ridge-1"]})
    after = model.refine(im, roof, g, graph, xyz, source)["reviewCrests"]
    assert lines(after)[target["id"]] == target


def synthetic(side=1.0):
    x, y = np.meshgrid(np.arange(0, 10, 0.075), np.arange(0, 10, 0.09))
    z = 16 + 0.26 * y + side * 0.56 * abs(x - 5)
    p = np.array([[5.0, 0.55], [5.0, 8.0]])
    frame = SimpleNamespace(
        points=np.column_stack([x.ravel(), y.ravel(), z.ravel()]),
        g=1.0,
        native=np.array([p]),
        primary=np.array([p + 0.03]),
        roof=box(0, 0, 10, 10),
        shift=lambda p: np.zeros(2),
        section=lambda p, kind: None,
    )
    hip = dict(id="head", kind="hip", source="directRoofCrests", points=[[5.0, 8.0], [7.5, 9.5]])
    return frame, model.Drawing(dict(lines=[hip], apexes=[]), frame)


@pytest.mark.parametrize("side,count", [(1.0, 1), (-1.0, 0), (0.0, 0)])
def test_new_valley_requires_two_rising_faces_and_reaches_the_edge_once(side, count):
    _, drawing = synthetic(side)
    model.add_valleys(drawing)
    model.add_valleys(drawing)
    new = [r for r in drawing.lines.values() if r["kind"] == "valley"]
    assert len(new) == count
    if new:
        assert new[0]["points"] == [[5.0, 0.0], [5.0, 8.0]]
        assert len(drawing.edits) == 1 and drawing.edits[0]["evidence"]["outlet"] == "eave"


def test_one_sided_returns_do_not_verify_a_valley_and_a_signed_line_keeps_its_type():
    frame, drawing = synthetic()
    p = frame.native[0]
    drawing.lines["signed"] = dict(id="signed", kind="hip", source="human", points=p.tolist())
    model.reclassify_valleys(drawing)
    model.add_valleys(drawing)
    assert drawing.lines["signed"]["kind"] == "hip" and not drawing.edits
    frame.points = frame.points[frame.points[:, 0] < 4.75]
    assert model.verified_trough(frame, p) is None


def test_measured_existing_valley_reaches_a_photographed_eave_without_adding_a_second_line():
    frame, drawing = synthetic()
    full = np.array([[5.0, 0.05], [5.0, 8.0]])
    frame.primary = np.array([full])
    frame.section = lambda p, kind: model.trough_fit(frame.points, p, np.zeros(2))
    short = [[5.0, 0.85], [5.0, 8.0]]
    drawing.lines["gully"] = dict(
        id="gully", kind="valley", source="directRoofCrests", points=short
    )
    model.finish_valley_at_eave(drawing, "gully")
    assert drawing.lines["gully"]["points"] == [[5.0, 0.0], [5.0, 8.0]]
    model.add_valleys(drawing)
    assert len(drawing.edits) == 1
    drawing.lines["gully"]["points"] = short
    frame.primary = np.array([[[5.0, 1.1], [5.0, 8.0]]])
    model.finish_valley_at_eave(drawing, "gully")
    assert drawing.lines["gully"]["points"] == short


def test_missing_laser_evidence_and_invalid_original_registration():
    im, roof, g, graph, xyz, original = case("1988124")
    out = model.refine(im, roof, g, graph, None, original)
    assert out["lines"] == graph["lines"] and out["reviewCrests"] == {
        **graph["reviewCrests"],
        "junctionEdits": [],
    }
    with pytest.raises(ValueError, match="pixel grid"):
        model.refine(im, roof, g, graph, xyz, Image.new("RGB", (im.width, im.height + 4)))


def test_release_replays_once_against_the_registered_parent():
    im, roof, g, graph, xyz, original = case("1965267")
    released = model.apply(im, roof, g, graph, xyz, original)
    assert (
        released["reviewCrests"] == model.refine(im, roof, g, graph, xyz, original)["reviewCrests"]
    )
    with pytest.raises(ValueError, match="registered v22"):
        model.apply(im, roof, g, released, xyz, original)
