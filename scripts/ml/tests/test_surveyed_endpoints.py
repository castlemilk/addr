import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_endpoint_completion as model
from scripts.ml import roof_gable_terminal_bearing as bearing
from shapely.geometry import Polygon

FIXTURES = Path(__file__).parent / "fixtures/surveyed-endpoints"


def inputs(uid):
    meta = json.loads((FIXTURES / "source.json").read_text())["roofs"][uid]
    source = FIXTURES / (uid + ".npz")
    assert model.parent.weighted.file_hash(source) == meta["sha256"]
    with np.load(source, allow_pickle=False) as f:
        return (
            Image.fromarray(f["rgb"]),
            Polygon(meta["roof"]),
            meta["g"],
            meta["parent"],
            f["earlier"].copy(),
            Image.fromarray(f["original"]),
        )


def test_truncated_crest_reaches_verified_gable_without_an_overlapping_extension():
    photo, roof, g, graph, xyz, native = inputs("2107512")
    before = deepcopy(graph)
    result = model.apply(photo, roof, g, graph, xyz, native)
    assert graph == before
    for src, out in ((graph, result), (graph["reviewCrests"], result["reviewCrests"])):
        (edit,) = out["endpointCompletionEdits"]
        (join,) = out["gableAbutments"]
        assert {r["id"] for r in edit["removed"]} == {"direct-valley-1", "recovered-valley-83"}
        assert len(edit["resolvedParallelChecks"]) == 1 and out["parallelChecks"] == []
        old = {r["id"]: r for r in src["lines"]}
        kept = {r["id"]: r for r in out["lines"]}
        assert kept["crest-ridge-1"] == old["crest-ridge-1"]
        for ridge, tip in zip(join["ridges"], join["visibleJoinPoints"], strict=True):
            assert tip in kept[ridge]["points"]
        assert len(edit["evidence"]["jumpsM"]) >= 2
    (change,) = [
        r
        for r in result["endpointCompletionEdits"][0]["lines"]
        if r["after"]["id"] == "crest-ridge-3"
    ]
    extension = g * np.linalg.norm(
        np.array(change["after"]["points"][0]) - change["before"]["points"][0]
    )
    assert 7.4 < extension < 8.5


def test_valley_arms_share_the_exact_node_in_both_outputs():
    photo, roof, g, graph, xyz, native = inputs("1938591")
    result = model.apply(photo, roof, g, graph, xyz, native)
    for out in (result, result["reviewCrests"]):
        (edit,) = out["endpointCompletionEdits"]
        assert edit["method"] == "valley_junction"
        assert edit["evidence"]["gapBeforeM"] == pytest.approx(1.44, abs=0.01)
        a, b = [r["after"]["points"] for r in edit["lines"]]
        assert set(map(tuple, a)) & set(map(tuple, b))


def test_last_ridge_fragment_follows_its_measured_bearing_to_the_step():
    photo, roof, g, graph, xyz, native = inputs("2107512")
    first = model.apply(photo, roof, g, graph, xyz, native)
    out = bearing.apply(photo, roof, g, first, xyz, native)
    (edit,) = out["endpointCompletionEdits"]
    (change,) = edit["evidence"]["terminalBearing"]
    assert change["ridge"] == "crest-ridge-2"
    assert change["score"][1] > change["score"][0] and change["contrast"][1] > change["contrast"][0]
    (north,) = [line for line in edit["lines"] if line["after"]["id"] == change["ridge"]]
    old, new = (np.array(north[key]["points"]) for key in ("before", "after"))
    assert abs(model.unit(old)[0] @ model.unit(new)[0]) > 0.99999
    assert north["after"]["points"][1] == out["gableAbutments"][0]["visibleJoinPoints"][0]
    assert first["endpointCompletionEdits"][0]["edge"] != edit["edge"]


@pytest.mark.parametrize("guard", ["human", "mixed_pair", "no_returns", "smooth_plane"])
def test_ambiguous_or_unsupported_shadow_is_preserved(guard):
    photo, roof, g, graph, xyz, native = inputs("2107512")
    layer = deepcopy(graph)
    shadow = next(row for row in layer["lines"] if row["id"] == "direct-valley-1")
    if guard == "human":
        shadow["source"] = "human"
    elif guard == "mixed_pair":
        layer["disputedPairs"] = [dict(lines=["direct-valley-1", "crest-ridge-3"])]
    elif guard == "no_returns":
        xyz = None
    else:
        xyz[:, 2] = 11 + 0.22 * xyz[:, 0] + 0.11 * xyz[:, 1]
    result = model.apply(photo, roof, g, layer, xyz, native)
    assert shadow in result["lines"]
    assert result["parallelChecks"] == layer["parallelChecks"]
    assert result["lines"] == layer["lines"]
