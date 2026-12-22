import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import roof_fold_consensus as model
from scripts.ml.query_scene_folds import query
from shapely.geometry import Polygon, box

endpoint = model.endpoint
RULE = dict(confirm=0.38, margin=0.15, terminal=0.72, sharedEndM=0.75)


def row(kind, points, name="test", source="directRoofCrests"):
    return dict(id=name, kind=kind, points=points, source=source, score=0.95)


def signal():
    x = np.zeros(len(endpoint.FEATURES), np.float32)
    x[5:9] = (np.log1p(10.0), np.log1p(6.0), 0.6, 1.0)
    return x


def test_unique_inside_corner_or_oblique_termination_protects_the_second_axis():
    for i in (-4, -3):
        x = signal()
        x[i] = 0.82
        assert model.evidence(x, 0.99, 0.01, 0.2, "valley", True, True, RULE) is None
    x = signal()
    x[20:22] = np.log1p([1.1, 0.12])
    assert model.evidence(x, 0.99, 0.01, 0.2, "valley", True, True, RULE) is None


def test_new_withdrawal_requires_a_shared_end_and_longer_supported_axis():
    x = signal()
    assert model.evidence(x, 0.90, 0.03, 0.60, "ridge", False, True, RULE)
    assert model.evidence(x, 0.90, 0.03, 0.88, "ridge", False, True, RULE) is None
    assert model.evidence(x, 0.90, 0.03, 0.60, "mixed", False, True, RULE) is None
    assert model.evidence(x, 0.90, 0.03, 0.60, "ridge", False, False, RULE) is None
    x[5] = x[6]
    assert model.evidence(x, 0.90, 0.03, 0.60, "ridge", False, True, RULE) is None


def test_two_unconnected_valleys_need_both_decisions_or_independent_ends_are_retained():
    x = signal()
    assert model.evidence(x, 0.65, 0.08, 0.32, "valley", True, False, RULE)
    assert model.evidence(x, 0.65, 0.08, 0.90, "valley", True, False, RULE) is None
    assert model.evidence(x, 0.65, 0.08, 0.90, "valley", True, True, RULE)


def test_native_measurements_find_a_real_crease_and_a_concave_roof_step():
    img = Image.new("RGB", (100, 100), "#777777")
    ImageDraw.Draw(img).rectangle((10, 38, 89, 40), fill="#eeeeee")
    f = endpoint.Aerial(img, box(5, 5, 95, 95), 0.1)
    along = endpoint.profile(f, np.array([[22, 39], [80, 39]]))
    off = endpoint.profile(f, np.array([[22, 61], [80, 61]]))
    assert along[0] > off[0] and along[1] > off[1]

    poly = Polygon([(5, 5), (90, 5), (90, 90), (55, 90), (55, 55), (5, 55)])
    for roof in (poly, Polygon(list(poly.exterior.coords)[::-1])):
        f = endpoint.Aerial(img, roof, 0.1)
        pts = np.array([[55, 55], [90, 5]], float)
        valley, _, _ = endpoint.tips(f, pts, "valley")
        hip, _, _ = endpoint.tips(f, pts, "hip")
        assert valley[0] == hip[1] == 1.0 and valley[1] < 0.01 and hip[0] < 0.01


def test_disagreement_and_human_axes_cannot_be_overwritten_by_a_close_machine_candidate():
    rows = [row("ridge", [[10, 20], [80, 20]], "a"), row("ridge", [[10, 23], [60, 23]], "b")]
    graph = dict(lines=rows, apexes=[dict(point=[10, 20])])
    pair = model.prior.Pair(
        (0, 1), np.zeros((2, len(model.prior.FEATURES))), (True, True), [38, 22], 0.3
    )
    xx = np.asarray([signal(), signal()])
    forward = dict(parallelResolutions=[dict(kept="a", withdrawn="b", evidence="learned pair")])
    reverse = dict(parallelResolutions=[dict(kept="b", withdrawn="a", evidence="learned pair")])
    policy = dict.fromkeys(model.GROUPS, RULE)

    def decide(first, second):
        return model.decide(graph, [pair], first, second, [[0.98, 0.01]], [xx], 0.1, policy)

    assert decide(forward, reverse)["lines"] == rows
    assert decide(forward, forward)["lines"] == rows[:1]
    rows[1]["source"] = "human"
    assert decide(forward, forward)["lines"] == rows


def test_registration_binds_both_verifiers_and_the_new_decision():
    previous, middle, current = model.releases()
    assert current["parent"] == model.prior.sha(endpoint.REGISTRATION.read_bytes())
    assert (
        previous[0]["version"] == model.prior.VERSION and middle[0]["version"] == endpoint.VERSION
    )
    assert all(np.isfinite(x).all() for x in middle[1].values())
    with pytest.raises(ValueError):
        model.registered(model.REGISTRATION.read_bytes(), b"stale weights")


def test_live_flagged_drawing_agrees_with_every_scored_vertex():
    data = json.loads(
        Path("docs/mooroolbark-residential/fold-consensus-v17/flagged-results.json").read_bytes()
    )
    assert data["registration"] == model.prior.sha(model.REGISTRATION.read_bytes())
    example = next(r for r in data["roofs"] if r["address"] == "6 Cottage Close")
    directory = Path("data/scenes") / example["scene"]
    if not (directory / (example["source"] + ".png")).is_file():
        pytest.skip("Local native photo required")
    scene = json.loads((directory / "latest.json").read_bytes())
    actual = query(
        Path("data"),
        example["scene"],
        example["object"],
        scene["model_signature"],
        consensus_folds=True,
    )
    assert actual["sourceSha256"] == example["source"]
    layer = actual["modelRetrace"]["reviewCrests"]
    for field in ("lines", "apexes", "parallelChecks", "parallelResolutions"):
        assert layer[field] == example["v17"][field]
    assert example["states"]["v15"] == "both" and example["states"]["v17"] == "A"


def test_guarded_review_reopens_a_disagreement_and_marks_its_two_untouched_axes():
    from scripts.ml import roof_fold_review as guarded

    a = row("ridge", [[1, 2], [20, 2]], "A")
    b = row("ridge", [[2, 5], [17, 5]], "B")
    graph = dict(lines=[a, b], apexes=[dict(id="tip", point=[1, 2])])
    d = dict(
        kept="A", withdrawn="B", keptKind="ridge", withdrawnKind="ridge", point=[8, 3], gapM=0.8
    )
    earlier = dict(**graph, parallelResolutions=[], parallelChecks=[])
    dropped = dict(lines=[a], apexes=graph["apexes"], parallelResolutions=[d], parallelChecks=[])
    out = guarded.safeguard(graph, dropped, earlier, dropped, lambda *_: None)
    assert out["lines"] == [a, b] and out["apexes"] == graph["apexes"]
    assert not out["parallelResolutions"] and out["parallelChecks"] == out["disputedPairs"]
    assert out["disputedPairs"][0]["lines"] == ["A", "B"]
    confirmed = guarded.safeguard(graph, dropped, dropped, dropped, lambda *_: None)
    assert confirmed["lines"] == [a] and not confirmed["disputedPairs"]


def test_guarded_scene_matches_the_scored_cottage_and_bellara_pairs():
    from scripts.ml import roof_fold_review as guarded

    report = Path("docs/mooroolbark-residential/fold-review-v17-1")
    receipt = json.loads((report / "flagged-results.json").read_bytes())
    assert receipt["registration"] == model.prior.sha(guarded.REGISTRATION.read_bytes())
    chosen = [r for r in receipt["roofs"] if r["states"]["v17.1"] != "both"]
    assert {r["address"] for r in chosen} == {"6 Cottage Close", "41A Bellara Drive"}
    for r in chosen:
        directory = Path("data/scenes") / r["scene"]
        if not (directory / (r["source"] + ".png")).exists():
            pytest.skip("Local original aerials required")
        scene = json.loads((directory / "latest.json").read_bytes())
        live = query(
            Path("data"), r["scene"], r["object"], scene["model_signature"], guarded_folds=True
        )
        assert live["sourceSha256"] == r["source"]
        assert live["modelRetrace"]["version"] == guarded.VERSION
        for field in ("lines", "apexes", "parallelChecks", "disputedPairs", "parallelResolutions"):
            assert live["modelRetrace"]["reviewCrests"][field] == r["v17.1"][field]


def test_the_two_removed_surveyed_folds_are_matched_by_identity_on_the_registered_roofs():
    import gzip

    from scripts.ml import roof_fold_review as guarded

    report = Path("docs/mooroolbark-residential/fold-review-v17-1")
    result = json.loads((report / "held-out.json").read_bytes())
    raw = (report / "held-out-roofs.json.gz").read_bytes()
    assert result["registration"] == model.prior.sha(guarded.REGISTRATION.read_bytes())
    assert result["ledger"] == model.prior.sha(raw)
    wanted = {
        "ID_F300A474-B139-4CE4-A3C4-99C70E486B25": ("ridge", 0),
        "ID_67CF01A4-1A45-4BDB-8509-10F0D6373EBD": ("valley", 1),
    }
    for item in json.loads(gzip.decompress(raw)):
        if item["id"] in wanted:
            kind, index = wanted.pop(item["id"])
            assert index in item["review"][kind]["lostV15"]
            assert index in item["review"][kind]["restored"]
    assert not wanted
