"""Frozen photo, review policy, geometry, ownership and replay failures."""

import gzip
import json
from copy import deepcopy

import pytest
from PIL import Image
from scripts.ml import roof_eave_strips as eaves
from scripts.ml.training import check_eave_strips as check
from shapely.geometry import box, mapping


def panel(prefix):
    with gzip.open(check.gate.OUT / "inputs.json.gz") as f:
        row = next(r for r in json.load(f) if r["id"].startswith("ID_" + prefix))
    row["image"]["path"] = str(check.gate.OUT / "photos" / (row["id"] + ".png"))
    return row


@pytest.mark.parametrize("prefix", ["0050B63D", "1464F8C8", "15ED7780", "D251E74E"])
def test_survey_improvement_without_lost_area(prefix):
    r = panel(prefix)
    pred = check.predict(r)
    assert pred["proposal"]["reviewOnly"]
    label = next(
        z for z in check.gate.stream(check.gate.OUT / "annotations.jsonl.gz") if z["id"] == r["id"]
    )
    s = check.grade(r, label, pred)
    assert s["outcome"] == "improved"
    assert s["after"]["lost"] == pytest.approx(s["before"]["lost"], abs=1e-6)
    frozen = check.read(check.OUT / "lock.json")["predictions"]["cases"]["benchmark"][r["id"]]
    assert json.loads(json.dumps(pred["proposal"])) == frozen["proposal"]


def test_ownership_and_no_mutation():
    r = panel("15ED7780")
    photo = check.image(r)
    roof = check.footprint(r["eave"])
    graph = dict(source="aerial", roofForm={"family": "mixed"}, lines=[])
    original = deepcopy(graph)
    assert eaves.review(graph, photo, roof, 0.125)["reviewOnly"]
    for flags in [
        dict(checked=True),
        dict(humanEdited=True),
        dict(locked=True),
        dict(shadowEave=dict(reviewOnly=True)),
        dict(roofForm={"family": "low-slope"}),
        dict(lines=[dict(source="manual")]),
        dict(roofFaces=[dict(checked=True)]),
    ]:
        assert eaves.review({**graph, **flags}, photo, roof, 0.125) is None
    assert graph == original


def test_keep_holes_on_both_sides_and_veto_real_openings():
    g = 0.125
    roof = box(15, 15, 135, 100)
    tiny = roof.difference(box(18, 44, 19, 45)).difference(box(80, 44, 81, 45))
    frame, _ = next(eaves.directions(tiny, g))
    p = eaves.partition(tiny, eaves.Side(frame, None, None), 3, g)
    assert p and len(p["upper"]["holes"]) == len(p["lower"]["holes"]) == 1
    assert check.footprint(p["upper"]).union(check.footprint(p["lower"])).equals(tiny)
    assert not list(eaves.directions(roof.difference(box(16, 42, 22, 48)), g))
    photo = Image.new("RGB", (160, 120), "#454545")
    assert not eaves.scan(photo, tiny, g)["proposal"]


@pytest.mark.parametrize(
    ("depth", "span", "veto"), [(1.5, 8, "thin rim"), (6, 5, "deep wing"), (3, 8, None)]
)
def test_strip_support(depth, span, veto):
    p = dict(
        upper=eaves.polygon(box(depth, 0, 14, span)),
        lower=eaves.polygon(box(0, 0, depth, span)),
        depthM=depth,
    )
    assert eaves.strip_veto(p, 1) == veto


def test_invalid_split_and_upper_loss_block_release_even_when_overlap_improves():
    row = dict(
        id="example",
        tile="example-tile",
        image={"sha256": "sha"},
        metresPerPixel=1,
        eave=eaves.polygon(box(0, 0, 10, 8)),
    )
    z = dict(
        id=row["id"],
        photo="sha",
        tile=row["tile"],
        g=1,
        usage="evaluation-only",
        policy="separate",
        light=dict(darkExtension=True),
        folds=dict(hip=[]),
        levels=[dict(outline=mapping(box(0, 0, 7, 8)))],
    )
    p = dict(
        upper=eaves.polygon(box(0, 0, 6.9, 8)),
        lower=eaves.polygon(box(6.9, 0, 10, 8)),
        reviewOnly=True,
    )
    proposal = dict(reason="review", candidates=1, proposal=p)
    result = check.grade(row, z, proposal)
    assert result["after"]["overlap"] > result["before"]["overlap"]
    assert check.blockers(dict(stats={"audit": {"example": result}})) == {"example": "upper loss"}
    assert check.grade(row, dict(z, policy="intact"), proposal)["outcome"] == "intact cut"
    assert check.grade(row, dict(z, policy="review"), proposal)["outcome"] == "uncertain"
    with pytest.raises(ValueError, match="Mismatched label"):
        check.grade(row, dict(z, usage="train"), proposal)
    p["lower"] = eaves.polygon(box(7, 0, 10, 8))
    with pytest.raises(ValueError, match="Invalid partition"):
        check.grade(row, z, proposal)


def test_frozen_replay_catches_different_roof_even_with_identical_totals():
    saved = check.read(check.OUT / "lock.json")["predictions"]
    trial = deepcopy(saved)
    rows = trial["cases"]["benchmark"]
    uid = next(iter(rows))
    rows["other"] = rows.pop(uid)
    with pytest.raises(ValueError, match="Changed eave"):
        check.check_snapshot(trial, saved)
