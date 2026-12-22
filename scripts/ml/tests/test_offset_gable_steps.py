from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_offset_gable_steps as model
from shapely.geometry import Polygon


def offset_wings():
    g = 0.125
    ring = np.array([[2, 2], [9, 2], [9, 18], [12, 18], [12, 25], [5, 25], [5, 18], [2, 18]])
    polygon = Polygon(ring / g)
    y, x = np.indices((224, 124)) * g
    shade = np.where(y < 18, 145 + 29 * np.sign(x - 5.5), 76 + 26 * np.sign(x - 8.5))
    image = Image.fromarray(shade.astype(np.uint8)).convert("RGB")
    within = ((x >= 2) & (x <= 9) & (y >= 2) & (y < 18)) | (
        (x >= 5) & (x <= 12) & (y >= 18) & (y <= 25)
    )
    heights = np.where(y < 18, 7 - 0.42 * abs(x - 5.5), 6.1 - 0.42 * abs(x - 8.5))
    xyz = np.column_stack([x[within], y[within], heights[within]])
    layer = dict(
        lines=[
            dict(
                id="main",
                kind="ridge",
                source="directRoofCrests",
                points=(np.array([[5.5, 3], [5.5, 15]]) / g).tolist(),
            ),
            dict(
                id="shadow",
                kind="valley",
                source="directValleyNet",
                points=(np.array([[5.25, 18.4], [8.7, 18.05]]) / g).tolist(),
            ),
        ],
        apexes=[],
        gableAbutments=[],
        endpointCompletionEdits=[],
        parallelChecks=[],
        disputedPairs=[],
    )
    graph = {
        **deepcopy(layer),
        "reviewCrests": deepcopy(layer),
        "version": model.parent.VERSION,
        "checkpointSha256": model.base.parent.weighted.file_hash(model.parent.REGISTRATION),
    }
    return image, polygon, g, graph, xyz


def test_missing_short_wing_and_both_step_endpoints():
    im, roof, g, graph, xyz = offset_wings()
    before = deepcopy(graph)
    out = model.apply(im, roof, g, graph, xyz, im)
    assert before == graph
    for layer in [out, out["reviewCrests"]]:
        (join,) = layer["gableAbutments"]
        assert [r["line"]["id"] for r in join["removedValleys"]] == ["shadow"]
        lines = {r["id"]: r for r in layer["lines"]}
        assert len(lines) == 2
        for key, tip in zip(join["ridges"], join["visibleJoinPoints"], strict=True):
            assert tip in lines[key]["points"]
            assert abs(tip[1] * g - 18) < 0.45
        (new,) = [v for k, v in lines.items() if k != "main"]
        assert new["points"][1][1] * g == pytest.approx(25, abs=0.02)


@pytest.mark.parametrize("guard", ["flat", "missing_points", "checked_shadow", "protected_ridge"])
def test_ambiguous_surface_and_checked_geometry(guard):
    im, roof, g, graph, xyz = offset_wings()
    if guard == "flat":
        xyz[:, 2] = 6 + 0.12 * xyz[:, 0]
    elif guard == "missing_points":
        xyz = None
    elif guard == "checked_shadow":
        graph["lines"][1]["checked"] = True
    else:
        graph["lines"][0]["humanEdited"] = True
    out = model.apply(im, roof, g, graph, xyz, im)
    if guard == "checked_shadow":
        assert graph["lines"][1] in out["lines"]
    else:
        assert graph["lines"] == out["lines"]


@pytest.mark.parametrize("safeguard", ["none", "manual_apex", "third_branch"])
def test_continuous_crest_merges_only_at_unbranched_inferred_vertex(safeguard):
    from scripts.ml import roof_gable_crest_alignment as aligned

    im, roof, g, graph, xyz = offset_wings()
    joint = [5.5 / g, 9 / g]
    for layer in (graph, graph["reviewCrests"]):
        line = layer["lines"][0]
        start = line["points"][0]
        line["points"] = [joint, line["points"][1]]
        layer["lines"].append(
            dict(
                id="upper-fragment", kind="ridge", source="directRoofCrests", points=[start, joint]
            )
        )
        layer["apexes"].append(
            dict(id="joint", point=joint, humanEdited=safeguard == "manual_apex")
        )
        if safeguard == "third_branch":
            layer["lines"].append(
                dict(
                    id="branch",
                    kind="hip",
                    source="directRoofCrests",
                    points=[joint, [8 / g, 7 / g]],
                )
            )
    old = model.apply(im, roof, g, graph, xyz, im)
    original = deepcopy(old)
    out = aligned.apply(im, roof, g, old, xyz, im)
    assert old == original
    for layer in (out, out["reviewCrests"]):
        if safeguard == "none":
            assert [e["method"] for e in layer["gableCrestRefinements"]] == ["continuous_crest"]
            assert "upper-fragment" not in [r["id"] for r in layer["lines"]]
            assert "joint" not in [a["id"] for a in layer["apexes"]]
        else:
            assert "upper-fragment" in [r["id"] for r in layer["lines"]]
            assert "joint" in [a["id"] for a in layer["apexes"]]


@pytest.mark.parametrize("continues", [False, True])
def test_visible_eave_and_roof_shadow_have_different_height_evidence(continues):
    from scripts.ml import roof_gable_eaves as eaves

    g = 0.1
    y, x = np.indices((160, 120)) * g
    ridge = np.array([[6.0, 3.0], [6.0, 12.0]])
    roof = Polygon([(20, 15), (100, 15), (100, 120), (20, 120)])
    photo = Image.fromarray(np.where(y < 11.1, 155, 52).astype(np.uint8)).convert("RGB")
    image = model.base.parent.Aerial(photo, roof, g, photo)
    select = (abs(x - 6) < 1.45) & (y > 8) & (y < 14)
    z = 8 - 0.35 * abs(x - 6)
    if not continues:
        z[y > 11.3] = 1
    xyz = np.column_stack((x[select], y[select], z[select]))
    found = eaves.observed_eave(image, xyz, ridge)
    if continues:
        assert found is None
    else:
        assert found is not None
        assert found[0][1] == pytest.approx(11.1, abs=0.21)
        assert all(near >= 9 and outside == 0 for near, outside in found[1]["roofReturns"])
