"""A model hint may meet an eave, courtyard or upper face without crossing it."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scripts.ml import valley_check_selection as selection
from scripts.ml import valley_endpoints as endpoints
from shapely.geometry import Polygon

DOCS = Path(__file__).resolve().parents[3] / "docs/mooroolbark-residential/valley-endpoints"


def test_first_courtyard_edge_stops_a_ray_and_an_unmarked_surface_abstains():
    roof = Polygon(
        [(8, 8), (140, 8), (140, 130), (8, 130)], [[(85, 55), (102, 55), (102, 88), (85, 88)]]
    )
    source = Image.new("L", (150, 140), 100)
    mark = ImageDraw.Draw(source)
    mark.rectangle((23, 70, 84, 95), fill=148)
    mark.line((20, 70, 84, 70), fill=38, width=2)
    line = np.array([[38.0, 70.0], [74.0, 70.0]])

    def fits(photo):
        context = endpoints.context(photo, roof, 0.12)
        return endpoints.landings(context, line, 1)

    candidates = fits(source)
    edge = next(r for r in candidates if r["kind"] == "eave")
    np.testing.assert_allclose(edge["points"], [85, 70], atol=1e-7)
    assert all(r["points"][0] <= 85.00001 for r in candidates)
    assert endpoints.choose(candidates, True) is not None
    assert endpoints.choose(fits(Image.new("L", source.size, 100)), True) is None


def test_well_supported_inner_face_takes_precedence_over_a_more_distant_eave():
    common = dict(native=21, support=0.89, beyond=0.34, junction=0.86, drop=2.5)
    step = dict(**common, distance=0.79, kind="face edge")
    eave = dict(**common, distance=2.8, kind="eave")
    assert endpoints.choose([eave, step], True) is step
    weak = {**step, "beyond": 0.90}
    assert endpoints.choose([weak, eave], True) is eave


def test_shortlist_uses_the_same_fitted_arm_in_either_endpoint_order():
    points = [[3.0, 4.0], [10.0, 11.0]]
    after = [[2.0, 3.0], [11.0, 12.0]]
    hint = dict(
        id="seam",
        points=after,
        endpointFit=dict(
            measuredPoints=points, ends=[dict(end=0, receivingLine="eave", extensionM=0.2)]
        ),
    )
    tr = dict(visibleSeams=[hint])
    reversed_check = dict(id="check", points=points[::-1])
    grown = endpoints.apply_to_checks([reversed_check], tr, 0.18)[0]
    assert grown["points"] == after[::-1] and grown["endpointFit"]["ends"][0]["end"] == 1
    assert endpoints.measured_trace(tr)["visibleSeams"][0]["points"] == points
    assert reversed_check["points"] == points[::-1] and tr["visibleSeams"][0]["points"] == after


def test_protected_measured_pairs_keep_their_slots():
    def row(ident, y, source):
        return dict(id=ident, points=[[0, y], [8, y]], score=0.7, source=source)

    curr = [row("a", 2, "ridgeEndReturn"), row("b", 6, "ridgeEndReturn")]
    prior = [row("c", 10, "surveyRanking"), row("d", 13, "surveyRanking")]
    tr = dict(junctionChecks=[row("e", 17, "junctionRanking")], visibleSeams=[])
    candidates = selection.entries(curr, prior, tr, [], 0.2)
    assert selection.options(candidates, curr, prior, tr, 0.2) == [(0, 1)]
    assert selection.select(curr, prior, tr, None, None, 0.2, []) == curr
    assert selection.entries([], prior, tr, [], 0.2) == []


def test_a_strong_current_survey_check_keeps_its_place_against_an_unpaired_challenger():
    def vote(key, y, prob, source):
        return dict(id=key, points=[[0, y], [12, y]], score=prob, source=source)

    anchor = vote("survey", 6, 0.89, "surveyRanking")
    second = vote("new", 17, 0.76, "junctionRanking")
    weaker = vote("weaker", 25, 0.38, "surveyRanking")
    trial = vote("alternative", 33, 0.95, "junctionRanking")
    trace = dict(visibleSeams=[], junctionChecks=[trial], retainSurveyScore=0.75)
    rows = selection.entries([anchor, second], [anchor, weaker], trace, [], 0.2)
    allowed = selection.options(rows, [anchor, second], [anchor, weaker], trace, 0.2)
    assert len(allowed) > 1
    assert all(0 in choice for choice in allowed)


def test_greenville_eight_endpoints_and_complementary_review_budgets():
    report = json.loads((DOCS / "human-edits.json").read_bytes())
    row = next(r for r in report["perRoof"] if r["scene"] == "house-25822")
    fitted = row["branches"]["after"]
    assert {r["mark"] for r in fitted} == {1, 2, 3, 4}
    assert max(max(r["endGapM"]) for r in fitted) < 0.30
    assert row["afterAll"]["matchedM"] / row["afterAll"]["markedM"] > 0.96
    assert (
        row["afterAll"]["confirmedFalsePositives"]
        == row["beforeAll"]["confirmedFalsePositives"]
        == 0
    )
    assert (
        len(row["review"]["after"]["shortlist"]) == len(row["review"]["before"]["shortlist"]) == 2
    )
