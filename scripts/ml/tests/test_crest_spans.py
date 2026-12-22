import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_crest_spans as model
from shapely.geometry import Polygon

FIXTURES = Path(__file__).parent / "fixtures/crest-spans"


def case(uid):
    spec = json.loads((FIXTURES / "cases.json").read_bytes())[uid]
    with np.load(FIXTURES / (uid + ".npz"), allow_pickle=False) as f:
        return Image.fromarray(f["rgb"]), Polygon(spec["roof"]), spec["g"], spec["graph"], f["xyz"]


def lines(tier):
    return {r["id"]: r for r in tier["lines"]}


def test_upper_crest_runs_from_the_step_to_its_hip_and_leaves_the_lower_crest_separate():
    im, roof, g, graph, xyz = case("2030776")
    original = deepcopy(graph)
    result = model.apply(im, roof, g, graph, xyz)
    assert original == graph
    before, after = (lines(x["reviewCrests"]) for x in (graph, result))
    old, fixed = (np.array(x["wing-ridge-1"]["points"]) * g for x in (before, after))
    u, length = model.solver.geometry.unit(old)
    assert length == pytest.approx(10.14, abs=0.01)
    assert (fixed - old[0]) @ u == pytest.approx([5.55, 11.69], abs=0.05)
    assert model.solver.geometry.unit(fixed)[1] == pytest.approx(6.15, abs=0.02)
    assert after["wing-ridge-1"]["points"][1] == after["crest-hip-1"]["points"][0]
    assert after["crest-ridge-2"] == before["crest-ridge-2"]
    assert "crest-ridge-1" not in after
    assert result["lines"] == graph["lines"]


def test_step_keeps_two_supported_wings_on_separate_axes():
    im, roof, g, graph, xyz = case("1992336")
    result = model.apply(im, roof, g, graph, xyz)["reviewCrests"]
    left, right = (
        np.array(lines(result)[k]["points"]) * g for k in ("crest-ridge-2", "detail-ridge-3")
    )
    u, _ = model.solver.geometry.unit(right)
    separation = abs((left[1] - right[0]) @ np.array([-u[1], u[0]]))
    assert separation > 1.10
    assert model.solver.geometry.unit(left)[1] > 8.6
    assert model.solver.geometry.unit(right)[1] > 9.8
    assert len(result["lines"]) == 2


def test_uncertain_valley_junction_keeps_both_existing_marks_for_review():
    im, roof, g, graph, xyz = case("5161375")
    result = model.apply(im, roof, g, graph, xyz)["reviewCrests"]
    assert not result["crestSpanEdits"]
    assert result["lines"] == graph["reviewCrests"]["lines"]


@pytest.mark.parametrize("revision", ["signed", "relabeled", "restored", "signed_apex"])
def test_archived_pair_cannot_overwrite_later_annotations(revision):
    im, roof, g, graph, xyz = case("2030776")
    review = graph["reviewCrests"]
    if revision == "signed":
        lines(review)["wing-ridge-1"]["source"] = "human"
    elif revision == "relabeled":
        lines(review)["wing-ridge-1"]["kind"] = "hip"
    elif revision == "restored":
        old = next(e for e in review["pointPlaneEdits"] if e["method"] == "remove_parallel")
        review["lines"].append({**old["before"], "source": "human"})
    else:
        next(a for a in review["apexes"] if a["id"] == "crest-apex-2")["source"] = "human"
    assert model.apply(im, roof, g, graph, xyz)["reviewCrests"] == {**review, "crestSpanEdits": []}


def test_missing_returns_preserve_the_entire_drawing_and_an_unrelated_checkpoint_is_rejected():
    im, roof, g, graph, _ = case("2030776")
    out = model.apply(im, roof, g, graph)
    assert out["reviewCrests"] == {**graph["reviewCrests"], "crestSpanEdits": []}
    with pytest.raises(ValueError, match="v21"):
        model.apply(im, roof, g, {**graph, "checkpointSha256": "unknown"})
