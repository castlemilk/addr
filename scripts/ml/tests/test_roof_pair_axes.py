import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_axis_selection as selection
from scripts.ml import roof_pair_axes as model
from scripts.ml.query_scene_folds import query
from shapely.geometry import box


def candidate(method, points, *, safe=0.93, quality=0.7, **values):
    values = {**dict.fromkeys(model.AXIS_FEATURES, 0.0), **values}
    return selection.Candidate(method, points, values, safe, quality)


POLICY = dict(native=0.8, independentEnd=0.7)


def test_two_independent_optical_creases_outweigh_a_single_anchored_ridge():
    a = candidate("long", [[0, 0], [20, 0]], is_ridge=1, two_native_peaks=0.8)
    b = candidate("short", [[1, 1], [17, 1]], is_ridge=1)
    pair = selection.Competition(("a", "b"), True, [8, 0.5], [a, b])
    assert selection.best_axis(pair, POLICY, True) is None


def test_realigning_one_already_visible_line_does_not_revive_its_old_partner():
    a = candidate("long", [[0, 0], [20, 0]], is_ridge=1, quality=0.4)
    b = candidate("short", [[0, 1], [13, 1]], is_ridge=1, quality=0.3)
    seam = candidate(
        "native",
        [[-0.1, 0.4], [21, 0.4]],
        is_ridge=1,
        centred=1,
        polarity=0.9,
        native_full=1,
        span_fraction=1.05,
    )
    pair = selection.Competition(("a", "b"), False, [8, 0.5], [a, b, seam])
    roof = dict(
        lines=[dict(id="a", kind="ridge", points=a.points)],
        parallelResolutions=[dict(kept="a", withdrawn="b")],
        apexes=[dict(point=[0, 0])],
    )
    old = deepcopy(roof)
    out = selection.resolve(roof, [pair], POLICY)
    assert roof == old
    assert out["lines"] == [dict(id="a", kind="ridge", points=seam.points)]
    assert out["parallelResolutions"] == roof["parallelResolutions"]
    assert (
        out["axisAdjustments"][0]["before"] == a.points
        and out["axisAdjustments"][0]["after"] == seam.points
    )


def test_valley_stays_on_the_inward_eave_and_close_pairs_do_not_cascade():
    a = candidate(
        "long",
        [[0, 0], [10, 7]],
        is_valley=1,
        first_corner=1,
        base_span_ratio=0.70,
        short_outside=0.02,
    )
    b = candidate(
        "short", [[1, 1], [8, 7]], is_valley=1, first_corner=0.15, near_eave=np.log1p(1.0)
    )
    pairs = [
        selection.Competition(("a", "b"), False, [2, 2], [a, b], "b"),
        selection.Competition(("b", "c"), False, [3, 3], [a, b], "c"),
    ]
    graph = dict(
        lines=[
            dict(id=n, kind="valley", points=p)
            for n, p in (("a", a.points), ("b", b.points), ("c", [[2, 2], [9, 7]]))
        ],
        parallelChecks=[dict(lines=["a", "b"]), dict(lines=["a", "c"])],
    )
    new = selection.resolve(graph, pairs, POLICY)
    assert [(r["id"], r["points"]) for r in new["lines"]] == [
        ("a", a.points),
        ("c", [[2, 2], [9, 7]]),
    ]
    assert new["parallelChecks"] == [dict(lines=["a", "c"])]
    assert len(new["axisAdjustments"]) == 1


def test_original_human_lines_and_other_resolutions_never_supply_duplicate_candidates():
    a = dict(id="manual", kind="ridge", source="human", points=[[10, 32], [75, 32]], score=1)
    b = dict(
        id="b", kind="ridge", source="directRoofCrests", points=[[12, 38], [72, 38]], score=0.9
    )
    graph = dict(lines=[a, b], apexes=[])
    pair = model.pair_model.Pair(
        (0, 1), np.zeros((2, len(model.pair_model.FEATURES))), (True, True), [39, 35], 0.60
    )
    frame = model.optical.Aerial(Image.new("RGB", (90, 80)), box(4, 4, 86, 74), 0.10)
    assert selection.prepare(frame, graph, graph, {}, [pair]) == []
    before = dict(graph, parallelResolutions=[dict(kept="b", withdrawn="another")])
    assert selection.prepare(frame, graph, before, {}, [pair]) == []


def test_topology_vote_needs_a_check_for_an_independent_photographed_endpoint():
    a = candidate("long", [[1, 5], [20, 5]], is_ridge=1, unique_short_end=0.78)
    b = candidate("short", [[3, 6], [18, 6]], is_ridge=1, centred=0.82)
    pair = selection.Competition(("a", "b"), False, [9, 5.5], [a, b], "a")
    assert selection.best_axis(pair, POLICY, True) is None
    b.features["centred"] = 0.15
    best, _, _ = selection.best_axis(pair, POLICY, True)
    assert best is a
    pair.prior_winner = None
    assert selection.best_axis(pair, POLICY, True) is None


def test_frozen_model_refuses_an_unbound_selection_policy():
    raw = json.loads(model.REGISTRATION.read_bytes())
    raw["selection"] = "0" * 64
    with pytest.raises(ValueError, match="selection"):
        selection.release(json.dumps(raw).encode(), model.parent.REGISTRATION.read_bytes())


def test_vigano_normal_scene_query_returns_one_full_ridge_between_the_end_hips():
    scene = "mooroolbark-50011498-17-118448-80407"
    root = Path("data")
    source = json.loads((root / "scenes" / scene / "latest.json").read_bytes())
    response = query(root, scene, "9122f6d4c3e21beb", source["model_signature"], single_axes=True)
    net = response["modelRetrace"]
    assert response["sourceSha256"] == source["image_sha256"] and net["version"] == model.VERSION
    review = net["reviewCrests"]
    lines = {r["id"]: r for r in review["lines"]}
    assert "crest-ridge-1" in lines and "detail-ridge-8" not in lines
    edit = next(a for a in review["axisAdjustments"] if a["kept"] == "crest-ridge-1")
    assert edit["before"] == edit["after"] == lines["crest-ridge-1"]["points"]
    assert not any("detail-ridge-8" in q["lines"] for q in review["parallelChecks"])
