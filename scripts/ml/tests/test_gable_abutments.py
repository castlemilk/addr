import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_gable_abutments as model
from shapely.affinity import affine_transform
from shapely.geometry import Point, Polygon

CASE = Path(__file__).parent / "fixtures/gable-abutments/1957307.npz"
LINE = "direct-valley-1"


@pytest.fixture(scope="module")
def roof():
    meta = json.loads(CASE.with_suffix(".json").read_text())
    assert model.weighted.file_hash(CASE) == meta["source"]["bundleSha256"]
    with np.load(CASE, allow_pickle=False) as a:
        return (
            Image.fromarray(a["rgb"]),
            Polygon(meta["roof"]),
            meta["metresPerPixel"],
            Image.fromarray(a["original"]),
            a["earlier"],
            a["later"],
            meta["baselines"],
        )


@pytest.mark.parametrize("version,metres", [("v23", 2.77), ("v24", 4.63)])
def test_both_laser_flights_distinguish_the_abutment_from_the_disputed_diagonal(
    roof, version, metres
):
    photo, ring, g, original, early, late, parents = roof
    graph = parents[version]
    saved = deepcopy(graph)
    for xyz in (early, late):
        out = model.apply(photo, ring, g, graph, xyz, original)
        for a, b in ((graph, out), (graph["reviewCrests"], out["reviewCrests"])):
            (join,) = b["gableAbutments"]
            (line,) = join["removedValleys"]
            assert line["line"]["id"] == LINE and line["shadow"]["contrast"] > 25
            assert np.linalg.norm(np.diff(line["line"]["points"], axis=0)) * g == pytest.approx(
                metres, abs=0.01
            )
            assert join["evidence"] == "aerial_and_heights" and len(join["height"]["stepsM"]) >= 2
            assert set(join["ridges"]) == {"crest-ridge-1", "crest-ridge-2"}
            assert all(r["kind"] not in ("valley", "hip") for r in b["lines"])
            (end,) = b["gableEndEdits"]
            assert set(h["line"]["id"] for h in end["removedHips"]) == {
                "crest-hip-1",
                "crest-hip-2",
            }
            assert 2.2 < end["extensionM"] < 2.6 and end["survey"]["supportedStations"] >= 5
            assert end["survey"]["crestBeyondTipM"] >= end["extensionM"] - 0.20
            before, after = end["ridgeBefore"], end["ridgeAfter"]
            assert before["id"] == after["id"] == "crest-ridge-1"
            endpoint = Point(after["points"][0])
            assert ring.covers(endpoint) and ring.boundary.distance(endpoint) * g <= 0.55
            assert before["points"][1] == after["points"][1]
            (change,) = end["apexes"]
            assert change["after"]["point"] == after["points"][0]
            assert {r["id"] for r in b["lines"]} == {
                r["id"] for r in a["lines"] if r["kind"] == "ridge"
            }
            assert [r for r in a["lines"] if r["kind"] == "ridge" and r["id"] != before["id"]] == [
                r for r in b["lines"] if r["id"] != after["id"]
            ]
    assert graph == saved


def test_aerial_only_keeps_the_visible_join_for_review(roof):
    photo, ring, g, _, _, _, _ = roof
    out = model.predict(photo, ring, g)
    for layer in (out, out["reviewCrests"]):
        (join,) = layer["gableAbutments"]
        assert join["evidence"] == "aerial_review" and join["height"] is None
        assert not layer["gableEndEdits"] and any(r["kind"] == "hip" for r in layer["lines"])
        assert np.linalg.norm(np.diff(join["visibleJoinPoints"], axis=0)) * g > 2
        assert not any(r["kind"] == "valley" for r in layer["lines"])


def test_visible_valley_and_sparse_heights_do_not_establish_an_abutment(roof):
    photo, ring, g, original, early, _, parents = roof
    layer = parents["v23"]
    image = model.Aerial(photo, ring, g, original)
    p = np.asarray(next(r["points"] for r in layer["lines"] if r["id"] == LINE)) * g
    u, _ = model.earlier.geometry.unit(p)
    along = (early[:, :2] - p[0]) @ u
    across = (early[:, :2] - p[0]) @ model.earlier.geometry.perpendicular(u)
    channel = early.copy()
    channel[:, 2] = 16 + 0.18 * along + 0.48 * abs(across)
    fit = model.earlier.planes.fit(channel, p)
    assert min(-fit.left, fit.right) > 0.35
    for xyz in (channel, early[:8]):
        out = model.check(layer, image, xyz)
        assert not out["gableAbutments"] and out["lines"] == layer["lines"]
    blank = model.Aerial(Image.new("RGB", photo.size, "gray"), ring, g, None)
    assert model.check(layer, blank, early)["lines"] == layer["lines"]


@pytest.mark.parametrize("guard", ["human", "pending", "verified", "junction"])
def test_preserves_signed_geometry_and_outstanding_decisions(roof, guard):
    photo, ring, g, original, early, _, parents = roof
    tier = deepcopy(parents["v23"])
    row = next(r for r in tier["lines"] if r["id"] == LINE)
    if guard == "human":
        row["source"] = "human"
    elif guard == "verified":
        row["typeSource"] = "heightVerified"
    elif guard == "pending":
        tier["disputedPairs"] = [{"lines": [LINE, "other"]}]
    else:
        tier["junctionEdits"] = [dict(lines=[dict(after=row)])]
    assert (
        model.check(tier, model.Aerial(photo, ring, g, original), early)["lines"] == tier["lines"]
    )


def test_rotated_roof_with_reversed_and_reordered_ridges(roof):
    photo, ring, g, original, early, _, parents = roof
    tier = deepcopy(parents["v23"])
    edge = photo.width - 1
    for row in tier["lines"]:
        pts = np.asarray(row["points"])[::-1]
        row["points"] = np.column_stack([pts[:, 1], edge - pts[:, 0]]).tolist()
    for apex in tier["apexes"]:
        x, y = apex["point"]
        apex["point"] = [y, edge - x]
    tier["lines"].reverse()
    cloud = np.column_stack([early[:, 1], edge * g - early[:, 0], early[:, 2]])
    image = model.Aerial(
        photo.transpose(Image.Transpose.ROTATE_90),
        affine_transform(ring, [0, 1, -1, 0, 0, edge]),
        g,
        original.transpose(Image.Transpose.ROTATE_90),
    )
    out = model.check(tier, image, cloud)
    assert [e["line"]["id"] for q in out["gableAbutments"] for e in q["removedValleys"]] == [LINE]
    assert [e["ridgeBefore"]["id"] for e in out["gableEndEdits"]] == ["crest-ridge-1"]


@pytest.mark.parametrize("guard", ["hip", "apex", "sloping_end", "extra_attachment"])
def test_keep_end_geometry_when_the_survey_or_another_annotation_disagrees(roof, guard):
    photo, ring, g, original, early, _, parents = roof
    image = model.Aerial(photo, ring, g, original)
    layer = deepcopy(parents["v23"])
    cloud = early.copy()
    ridge = next(r for r in layer["lines"] if r["id"] == "crest-ridge-1")
    p = np.asarray(ridge["points"]) * g
    if guard == "hip":
        next(r for r in layer["lines"] if r["kind"] == "hip")["source"] = "human"
    elif guard == "apex":
        next(a for a in layer["apexes"] if a["point"] == ridge["points"][0])["source"] = "human"
    elif guard == "extra_attachment":
        layer["lines"].append(
            dict(
                id="observed-crease",
                kind="valley",
                source="human",
                points=[ridge["points"][0], [72, 60]],
            )
        )
    else:
        u, _ = model.earlier.geometry.unit(p)
        outward = np.maximum(0, (p[0] - cloud[:, :2]) @ u)
        cloud[:, 2] -= 0.36 * outward
    out = model.check(layer, image, cloud)
    assert out["gableAbutments"] and not out["gableEndEdits"]
    assert out["lines"] == [r for r in layer["lines"] if r["id"] != LINE]
    assert out["apexes"] == layer["apexes"]
