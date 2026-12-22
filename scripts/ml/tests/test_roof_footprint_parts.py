"""Regression checks for whole footprints, measured steps and retained surfaces."""

import cv2
import numpy as np
import pytest
from scripts.ml.roof_footprint_parts import (
    disposition,
    panels,
    route,
    step_candidates,
    strongest_run,
)
from scripts.ml.training.replay_footprint_parts import (
    LOCAL,
    OUT,
    PREV,
    PRIOR,
    digest,
    footprint,
    infer,
    polygon,
    read,
    splits,
    weights,
)
from shapely.geometry import Polygon, box


def cases():
    return {z["code"]: z for z in read(OUT / "cases.json")}


def replay(n):
    v = cases()[str(n)]
    k = v["id"]
    old = read(PREV / "predictions.json")["rows"][k]
    r = read(OUT / "predictions.json")["rows"][k]
    frame = r["frame"]
    rgb = cv2.imread(str(OUT / frame["src"]))[:, :, ::-1].copy()
    p = Polygon(old["ring"], r["holes"])
    decision = route(p, old["panels"], rgb, np.asarray(frame["offset"]), r["g"], *weights(), infer)
    assert decision["decision"] == r["decision"]
    np.testing.assert_allclose(decision["main"], r["main"], atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(decision["parts"], r["parts"], atol=1.0e-6, rtol=0)
    return v, p, r


def test_projection_can_neither_hide_overlap_nor_fill_a_gap():
    main = box(0, 0, 10, 8)
    with pytest.raises(ValueError, match="Overlapping"):
        footprint(main, [list(box(9, 0, 12, 8).exterior.coords)])
    assert footprint(main, [list(box(10.01, 0, 12, 8).exterior.coords)]).geom_type == "MultiPolygon"
    assert footprint(main, []).equals(main)
    assert not list(panels(main, [dict(display=False)], 1))


def test_existing_covered_corner_gets_identical_treatment_in_both_arms():
    v, p, r = replay(231)
    main = Polygon(r["main"])
    cover = Polygon(r["parts"][0])
    assert main.equals(p)
    assert cover.intersection(main).area == 0
    assert main.boundary.intersection(cover.boundary).length * r["g"] == pytest.approx(
        11.79, abs=0.01
    )
    assert v["oldFull"] == v["after"]
    assert v["metrics"]["main"]["falseAddition"] and v["metrics"]["legacy"]["falseAddition"]
    for k in ["prior", "new"]:
        assert v["metrics"][k]["recovered"] and not v["metrics"][k]["falseAddition"]
        assert v["metrics"][k]["iou"] == pytest.approx(0.79534, abs=0.00001)
    assert r["decision"] == "separate" and len(r["parts"]) == 1


def test_supported_main_eave_does_not_extend_the_ambiguous_strip():
    v, p, r = replay(215)
    assert r["decision"] == "height unresolved"
    assert Polygon(r["parts"][0]).difference(p).area < 1.0e-6
    assert not v["metrics"]["prior"]["recovered"]
    assert v["metrics"]["new"]["share"] > 0.95
    assert v["delta"]["outside"] < 1.0e-6 and v["delta"]["lost"] < 1.0e-6
    assert v["delta"]["inside"] == pytest.approx(4.84, abs=0.01)
    opt = r["options"][0]
    # The rejected longer awning crosses the edit. Retain it for review.
    assert Polygon(opt["part"]).difference(p.union(Polygon(v["ref"]))).area * r["g"] ** 2 > 4.9
    assert (
        Polygon(v["after"]).difference(Polygon(v["oldFull"])).difference(Polygon(v["ref"])).area
        < 1.0e-6
    )


def test_no_edge_no_change_and_duplicate_edges_count_once():
    p = Polygon([(0, 0), (60, 0), (70, 15), (130, 15), (130, -60), (0, -60)])
    assert not list(step_candidates(p, np.empty((0, 2, 2)), 0.1, np.eye(2)))
    assert (
        strongest_run(
            np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 1.5, 0.0]]), 0, 5, -0.1, 0.1, 0
        )[2]
        == 1.5
    )
    assert disposition("block", 0.999, 0.999, 0.999, 0, read(OUT / "model.json")) == "review"


def test_separate_unverified_block_stays_out():
    v, p, r = replay(227)
    assert r["decision"] == "withhold" and not r["parts"]
    assert r["options"][0]["mode"] == "block"
    assert polygon(r["footprint"]).equals(p)
    assert not v["metrics"]["new"]["recovered"]


def test_frozen_benchmark_preserves_controls_and_prior_successes():
    rows = cases()
    lock = read(OUT / "predictions.json")
    result = read(OUT / "results.json")
    assert lock["baseline"] == digest(PREV / "predictions.json")
    assert lock["model"] == digest(OUT / "model.json")
    assert result["predictions"] == digest(OUT / "predictions.json")
    assert result["references"] == digest(LOCAL / "local-labels.json")
    assert result["queue"] == digest(PRIOR / "skipped.json")
    assert result["cases"] == digest(OUT / "cases.json")
    assert not splits().intersection(lock["rows"])
    assert len(rows) == 190 and sum(v["group"] == "edited" for v in rows.values()) == 56
    for v in rows.values():
        z = lock["rows"][v["id"]]
        assert polygon(z["footprint"]).equals(footprint(Polygon(z["main"], z["holes"]), z["parts"]))
        assert v["metrics"]["new"]["iou"] >= v["metrics"]["prior"]["iou"] - 1.0e-7
        if v["group"] == "accepted":
            assert not z["parts"] and v["before"] == v["after"]
        if v["metrics"]["prior"]["recovered"]:
            assert v["metrics"]["new"]["recovered"]
    missed = {
        v["code"]
        for v in rows.values()
        if v["kind"] == "wing" and not v["metrics"]["new"]["recovered"]
    }
    assert missed == {"213", "227", "230", "233", "241"}
    assert result["stats"]["edited"]["new"]["falseAddition"] == 0


def test_rejected_experiment_does_not_reach_the_default():
    final, trial = (read(OUT / path) for path in ("survey.json", "attachment-trial.json"))
    assert not final["unconfirmedAttachmentsEnabled"] and trial["unconfirmedAttachmentsEnabled"]
    assert final["model"] == trial["model"] == digest(OUT / "model.json")
    assert final["total"]["search"]["roofs"] == 3319
    assert final["total"]["search"].get("falseAddition", 0) == 0
    assert trial["total"]["search"]["falseAddition"] == 14
    assert final["total"]["proposals"]["split"] > 800
