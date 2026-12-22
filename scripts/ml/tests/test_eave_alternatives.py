"""Prevent strong polygon scores or a late translation from hiding edge failures."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.ml import roof_eave_alternatives as alt
from scripts.ml import roof_eave_decision as decision
from scripts.ml import roof_eave_translation as shift
from shapely import Polygon, box

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs/roof-model-loops/eave-alternatives"
PHOTOS = ROOT / ".run/roof-model-loop/eave-alternatives/blind"


def read(name):
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def cases():
    report = read("report")
    for name, digest in (
        ("locked", report["lock"]),
        ("predictions", read("locked")["predictions"]),
    ):
        assert hashlib.sha256((DATA / f"{name}.json").read_bytes()).hexdigest() == digest
    return report["cases"]


def test_support_distance_is_independent_of_corner_numbering():
    frame = alt.edges.frame(box(90, 80, 220, 180), 0.1, (300, 320, 3))
    for i in range(4):
        for amount in (-0.4, 0.7):
            q = alt.edges.slide(frame, 0.1, i, amount)
            for polygon in (q, Polygon(list(q.exterior.coords)[::-1])):
                np.testing.assert_allclose(
                    alt.displacement(frame, polygon, 0.1), np.eye(4)[i] * amount, atol=1e-7
                )


def test_missing_evidence_and_competing_sides():
    for x in [[0] * 43, [0] * 43 + [float("nan")]]:
        with pytest.raises(ValueError, match="Bad edge evidence"):
            decision.predict([dict(x=x)], {})
    x = np.zeros(44)
    x[24], x[26] = 0.5, 0.2
    items = [dict(x=x, source="small", move=0.4, score=0.9, edge=i) for i in (0, 1)]
    assert decision.select("offset", items, 0.85) == ("trial", "whole outline")
    assert decision.select("review", items, 0.85) == ("hold", "competing sides")
    assert decision.select("review", items[:1], 0.85)[0] == 0
    assert decision.select("review", items[:1])[0] == "trial"


def test_prior_repairs_and_path_control(cases):
    for group, codes in [
        ("confirm_source", ["R16"]),
        ("disputes_source", ["H03", "H10", "H13"]),
        ("archive_clean", ["6B72A286"]),
    ]:
        for code in codes:
            v = next(r["values"] for r in cases[group] if r["code"] == code)
            assert v["chosen"]["maxM"] == v["parent"]["maxM"] < v["review"]["maxM"]
    assert cases["main_source"][0]["values"]["chosen"]["maxM"] < 0.35


def test_adverse_results_cannot_disappear(cases):
    loss = next(
        r for r in cases["archive_outward"] if (r["code"], r["index"]) == ("423A921D", 11)
    )
    assert loss["stage"] == "skipped fit"
    assert loss["values"]["review"]["maxM"] < 0.01
    assert loss["values"]["chosen"]["maxM"] == 1
    audit = read("audit")
    assert audit["decision"] == "hold"
    assert audit["veto"]["archive_outward"] == [["423A921D", 11]]
    assert audit["veto"]["disputes_source"] == [["H08", 0]]
    assert sorted(audit["veto"]["unanswered_moves"]) == ["B21", "B29", "B30"]
    assert len(audit["independent"]["vs_trial"]["hidden_by_overlap"]) == 7
    assert audit["independent"]["learned_changes"] == []


def test_ambiguous_wide_offset_cannot_enter_scores(cases):
    record = read("wide")
    assert len(set(record["checked"])) == 32
    r = next(r for r in record["cases"] if r["code"] == "B11")
    assert r["votes"] == 1 and r["blocked"] == "ambiguous offset"
    assert r["proposal"] is None
    assert (
        next(r["values"]["chosen"]["maxM"] for r in cases["sample_source"] if r["code"] == "B11")
        > 4
    )


def test_translation_preserves_width_and_checks_new_area(cases):
    source = next(r for r in read("predictions") if r["code"] == "B04")
    path = PHOTOS / "B04.png"
    if not path.is_file():
        pytest.skip("Local Swiss aerial cache unavailable")
    rgb = cv2.imread(str(path))[:, :, ::-1].copy()
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == source["sha"]
    p, g = Polygon(source["p"]), source["g"]
    action = source["actions"]["chosen"]
    assert shift.alternative(p, rgb, g, None, action) is None
    r = shift.alternative(p, rgb, g, [], action)
    q = Polygon(r["proposal"])
    assert q.area == pytest.approx(p.area)
    reference = Polygon(next(r["points"] for r in read("independent") if r["code"] == "B04"))
    assert q.hausdorff_distance(reference) * g < 0.5
    assert (
        next(r["values"]["chosen"]["maxM"] for r in cases["sample_source"] if r["code"] == "B04")
        > 1.2
    )
    blocked = shift.alternative(p, rgb, g, [q.difference(p)], action)
    assert blocked["blocked"] == "new intersection" and blocked["proposal"] is None


def test_review_locates_the_scored_gap_and_preserves_the_drawing():
    gallery = read("queue-gaps")
    assert gallery["training"] is False
    cards = gallery["cards"]
    assert len(cards) == len({c["name"] for c in cards}) == 113
    hidden = {c["name"] for c in cards if c["hidden"]}
    problems = read("audit")["independent"]["vs_trial"]["hidden_by_overlap"]
    assert hidden == {code for code, _ in problems}
    for c in cards:
        for ends, score in zip(c["gaps"], c["scores"], strict=True):
            if score is None:
                assert ends == []
                continue
            measured = np.linalg.norm(np.subtract(*ends)) * c["g"]
            assert measured == pytest.approx(score["maxM"], abs=0.000051)
    lost = next(c for c in cards if c["status"] == "Lost repair")
    assert lost["name"] == "423A921D-11" and lost["group"] == "Simulated extension"


def test_reachability_is_separate_from_actual_confirmation():
    probe = read("directions")
    assert probe["parent"] == hashlib.sha256((DATA / "wide.json").read_bytes()).hexdigest()
    assert probe["reviewOnly"] and [r["code"] for r in probe["cases"]] == read("wide")["checked"]
    assert [(v["starts"], v["fewerThanTwo"]) for v in probe["coverage"]] == [
        (8, 3416),
        (12, 472),
        (16, 0),
    ]
    (r,) = (r for r in probe["cases"] if r["starts"])
    assert r["code"] == "B11" and r["rivals"] == 0
    assert r["agreeing"] == 3 and r["newStartsAgreeing"] == 2
    assert all(not trial["conflict"] for trial in r["starts"])
    assert max(np.ptp([trial["shift"] for trial in r["starts"]], axis=0)) < 0.1
