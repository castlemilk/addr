"""The Mooroolbark redraw is offline evidence, separate from authoritative labels."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
from scripts.ml.training import train_redrawn_eaves as train
from scripts.ml.training.diagnose_redrawn_eaves import match
from scripts.ml.training.report_redrawn_eaves import review_attachments
from scripts.ml.training.roof_redraw import (
    OUT,
    bridge_returns,
    complete_square,
    digest,
    label,
    read,
    square_eave_corner,
    unproject,
)
from shapely.geometry import Polygon


def test_placement_preserves_order_rotation_and_scale():
    p = unproject("h 2540 7560", [200, 150, 200, np.pi / 2])
    assert np.allclose(p, [[220, 100], [220, 200], [180, 200], [180, 100]])
    assert np.allclose(unproject("m 2540 7560", [200, 150, 100, np.pi / 2], 2), p)


def test_reject_bad_shape_and_downgrade_invisible_edges():
    im = np.full((100, 100, 3), 150, np.uint8)
    meta = dict(n=1, g=0.12)
    with pytest.raises(ValueError, match="invalid perimeter"):
        label(meta, "h", [[5, 5], [60, 60], [60, 5], [5, 60]], im, np.zeros(2))
    with pytest.raises(ValueError, match="invalid perimeter"):
        label(meta, "h", [[5, 5], [60, 5], [60, 120]], im, np.zeros(2))
    a = label(meta, "h", [[5, 5], [60, 5], [60, 60], [5, 60]], im, np.zeros(2))
    assert all(e["confidence"] == "low" for e in a["edges"])


def test_no_human_leak_or_unreviewed_promotion():
    data = read(OUT / "current.json")
    rows = data["cases"]
    assert len(rows) == len(set(r["id"] for r in rows)) == 339
    assert Counter(a["confidence"] for r in rows for a in r["annotations"]) == {
        "high": 133,
        "medium": 159,
        "low": 28,
    }
    assert all(
        r["reviewOnly"] and not r["trainingEligible"] and not r["humanReviewed"] for r in rows
    )
    assert all(
        Polygon(a["ring"]).is_valid and len(a["ring"]) == len(a["edges"])
        for r in rows
        for a in r["annotations"]
    )
    assert data["experiment"] == digest(OUT / "detail/ranker.json")
    blocked = [r for r in rows if r["experimentRole"] == "evaluation" or not r["eligiblePool"]]
    tiles = set().union(*map(train.tiles, blocked))
    frames = {r["frame"] for r in blocked}
    used = [r for r in rows if r["fitEdges"]]
    assert len(used) == 20 and sum(len(r["fitEdges"]) for r in used) == 135
    for r in used:
        assert not r["referenceSeen"] and r["scope"] == "unlabelled-address"
        assert not tiles & train.tiles(r) and r["frame"] not in frames
        assert r["split"] == "train" and r["eligiblePool"]
        assert all(
            v["weight"] > 0 and r["annotations"][0]["edges"][v["edge"]]["confidence"] != "low"
            for v in r["fitEdges"]
        )
    altered = deepcopy(used[0])
    altered["referenceSeen"] = True
    with pytest.raises(ValueError, match="Protected source"):
        train.train([altered], {altered["id"]: "fit"}, OUT)


def test_photo_shift_sign_and_inconsistent_halves():
    search = np.random.default_rng(57).integers(1, 255, (160, 160), dtype=np.uint8)
    original = search[12:140, 21:149].copy()
    assert np.allclose(match(original, search), [5, -4])
    original[:, 64:] = search[22:150, 82:146]
    assert match(original, search) is None


def test_detail_fit_did_not_override_benchmark_failures():
    results = read(OUT / "detail/results.json")
    assert results["groups"]["edited"]["count"] == 56
    assert results["groups"]["accepted"]["count"] == 134
    assert read(OUT / "detail/ranker.json")["reviewOnly"]
    assert results["groups"]["edited"]["worse"] > 0
    assert read(OUT / "review.json")["250"]["parts"][0]["trainingEligible"] is False


def test_square_requires_visible_depth_and_clear_return():
    base = [[10, 30], [60, 30], [60, 70], [10, 70]]
    for ring in (base, [base[1], base[0], base[3], base[2]]):
        footprint = Polygon(complete_square(ring, 0, 10, 40, 30.5))
        assert footprint.bounds == (10, 0, 60, 70)
        assert footprint.covers(Polygon(base))
        assert footprint.area == Polygon(base).area + 900
        with pytest.raises(ValueError, match="Inconsistent square evidence"):
            complete_square(ring, 0, 10, 40, 24)
    inside_return = [[0, 0], [60, 0], [50, 20], [75, 20], [75, 0], [100, 0], [100, 90], [0, 90]]
    with pytest.raises(ValueError, match="overlaps"):
        complete_square(inside_return, 2, 1, 21, 20)


def test_sweetland_canopy_is_an_inferred_perimeter_only():
    review = read(OUT / "review.json")["250"]
    prior = review["priorReview"]["ring"]
    row = next(r for r in read(OUT / "current.json")["cases"] if r["id"] == review["id"])
    assert row["experimentRole"] == "evaluation" and not row["fitEdges"]
    assert not row["trainingEligible"] and row["sha256"] == review["sourceSha256"]
    current = row["annotations"][0]
    left, right, corner = row["parts"]
    assert not any(part["trainingEligible"] for part in row["parts"])
    assert left["roofForm"] == right["roofForm"] == "unknown"
    earlier, square, extension = review["history"]
    separate = square["annotation"]["ring"]
    assert separate == complete_square(earlier["annotation"]["ring"], **square["parts"][1]["basis"])
    with pytest.raises(ValueError, match="continuous cover"):
        bridge_returns(separate, **extension["parts"][0]["basis"])
    ring = current["ring"]
    assert ring[1:5] == separate[5:9]
    assert ring[5:] == prior[5:] and ring[8] == corner["point"]
    assert review_attachments(row, review, ring) == [left, right]
    with pytest.raises(ValueError, match="meet the reviewed eave"):
        review_attachments(row, review, prior)
    for part in [left, right]:
        assert Polygon(ring).intersection(Polygon(part["ring"])).area < 1e-6
    points = np.array(ring)
    assert abs((points[7] - points[8]) @ (points[9] - points[8])) < 0.01
    assert np.linalg.norm(points[8] - separate[16]) * row["g"] == pytest.approx(0.90, abs=0.01)
    assert (Polygon(prior).area - Polygon(ring).area) * row["g"] ** 2 == pytest.approx(
        45.719, abs=0.001
    )
    assert [(e["start"], e["confidence"]) for e in current["edges"] if e.get("inferred")] == [
        (7, "low"),
        (8, "low"),
    ]


def test_only_join_equal_depth_returns_and_never_shorten_an_eave():
    ring = [
        [0, 20],
        [10, 20],
        [10, 5],
        [20, 5],
        [20, 20],
        [30, 20],
        [30, 5],
        [40, 5],
        [40, 20],
        [50, 20],
        [50, 50],
        [0, 50],
    ]
    assert bridge_returns(ring, 1, 8, continuous_cover=True) == ring[:3] + ring[7:]
    with pytest.raises(ValueError, match="shorten"):
        square_eave_corner(ring, 10)
    ring[7][1] = 12
    with pytest.raises(ValueError, match="share a rear eave"):
        bridge_returns(ring, 1, 8, continuous_cover=True)


def test_corner_screen_never_changes_a_ring_or_uses_colour_alone():
    from scripts.ml.training.roof_review_checks import corner_flags

    notched = [[10, 10], [80, 10], [80, 60], [60, 60], [60, 80], [10, 80]]
    green = np.full((100, 100, 3), [65, 120, 54], np.uint8)
    original = deepcopy(notched)
    f = corner_flags(notched, green, np.zeros(2), 0.12)
    assert len(f) == 1 and f[0]["corner"] == [80.0, 80.0]
    assert f[0]["addedM2"] == pytest.approx(5.76)
    assert corner_flags(notched, np.full_like(green, 90), np.zeros(2), 0.12) == []
    assert corner_flags(notched, green, np.array([25, 0]), 0.12) == []
    assert corner_flags([[10, 10], [80, 10], [80, 80], [10, 80]], green, np.zeros(2), 0.12) == []
    assert notched == original


def test_rechecks_keep_unresolved_proposals_out_of_current_geometry():
    rows = {r["n"]: r for r in read(OUT / "current.json")["cases"]}
    first = {r["n"]: r for r in read(OUT / "annotations.json")["cases"]}
    reviews = read(OUT / "review.json")
    batch = read(OUT / "canopy-comparison.json")
    assert batch["count"] == 10 and batch["limitedCount"] == 3
    assert {r["number"] for r in batch["cases"] if r["decision"] == "revised"} == {
        207,
        211,
        218,
        230,
    }
    for r in batch["cases"]:
        n = r["number"]
        row = rows[n]
        assert not row["fitEdges"] and row["referenceSeen"]
        before, after = r["raw"]["before"], r["raw"]["retained"]
        if r["decision"] == "hold":
            assert reviews[str(n)]["option"]["annotation"] != row["annotations"][0]
            assert row["annotations"] == first[n]["annotations"] and before == after
        else:
            assert after["iou"] > before["iou"]
            for key in ["missingM2", "excessM2"]:
                assert after[key] < before[key]
    screen = read(OUT / "canopy-screen.json")
    assert screen["flaggedRecords"] == 45 and screen["corners"] == 50
    assert {r["number"] for r in screen["cases"] if r["rechecked"]} == {33, 269, 289}
    for n in [33, 269, 289]:
        row = rows[n]
        assert row["passType"] == "second aerial review"
        assert not row["referenceSeen"] and not row["fitEdges"]
        assert reviews[str(n)]["priorReview"] == first[n]["annotations"][0]
        assert all(
            e["confidence"] == "low" for e in row["annotations"][0]["edges"] if e.get("inferred")
        )
    diane = rows[269]
    main = diane["annotations"][0]["ring"]
    (cover,) = review_attachments(diane, reviews["269"], main)
    assert Polygon(main).area * diane["g"] ** 2 == pytest.approx(116.7, abs=0.1)
    assert cover["areaM2"] == pytest.approx(75, abs=0.1)


def test_visible_training_keeps_only_screened_edges_and_rejects_drift():
    from scripts.ml.training import train_visible_eaves as v

    snapshot = read(OUT / "current.json")
    manifest = read(v.INSPECTION)
    training, allowed = v.selection(snapshot, manifest)
    assert len(training) == 20 and sum(map(len, allowed.values())) == 69
    weights = read(v.REPORT / "ranker.json")
    assert weights["reviewOnly"] and not weights["trainingEligible"]
    assert weights["inspection"] == digest(v.INSPECTION)
    assert allowed == {k: {e["edge"] for e in edges} for k, edges in weights["used"].items()}
    tampered = deepcopy(manifest)
    one = tampered["cases"][0]
    one["keep"].append(int(next(iter(one["skip"]))))
    with pytest.raises(ValueError, match="Unreviewed"):
        v.selection(snapshot, tampered)
    training[0]["referenceSeen"] = True
    with pytest.raises(ValueError, match="protected"):
        v.selection(snapshot, manifest)


def test_visible_trial_uses_disjoint_frames_and_preserves_baseline():
    from scripts.ml.training import train_visible_eaves as v

    rows = {r["id"]: r for r in read(OUT / "current.json")["cases"]}
    folds = read(v.REPORT / "calibration.json")["folds"]
    assert len(folds) == 12
    for fold in folds:
        locked = set().union(*(train.tiles(rows[k]) for k in fold["checks"]))
        for key in fold["fit"]:
            assert rows[key]["frame"] != fold["frame"] and not locked & train.tiles(rows[key])
    score = read(v.REPORT / "results.json")
    assert score["reviewOnly"] and not score["production"]
    assert score["snapshot"] == digest(OUT / "current.json")
    assert score["model"] == digest(v.REPORT / "ranker.json")
    for scope, before in read(OUT / "detail/results.json")["groups"].items():
        group = score["groups"][scope]
        assert group["count"] == before["count"]
        assert group["original"]["iou"] == pytest.approx(before["original"])
        for version in v.VARIANTS:
            assert (
                sum(group[version][name] for name in ("improved", "worsened", "unchanged"))
                == group["count"]
            )
