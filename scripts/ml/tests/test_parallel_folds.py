import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_parallel_folds as model
from shapely.geometry import Polygon, box


def axis(name, y, kind="ridge", source="directRoofCrests", ends=(10, 70)):
    return dict(id=name, kind=kind, points=[[ends[0], y], [ends[1], y]], source=source, score=0.95)


def pair(ids, eligible=(True, True)):
    return model.Pair(
        ids, np.zeros((2, len(model.FEATURES)), dtype=np.float32), eligible, [40, 22], 0.4
    )


def policy():
    return dict.fromkeys(
        (*model.KINDS, "mixed"), dict(probability=0.80, margin=0.20, native="off", wing="off")
    )


def test_resolution_preserves_full_winner_geometry_and_cannot_cascade_across_three_folds():
    layer = dict(lines=[axis("a", 20), axis("b", 24), axis("c", 28)], apexes=[dict(point=[10, 20])])
    found = model.resolve(
        layer, [pair((0, 1)), pair((1, 2))], [[0.98, 0.01], [0.92, 0.05]], policy()
    )
    assert found["lines"] == [layer["lines"][0], layer["lines"][2]]
    assert found["apexes"] == layer["apexes"] and len(layer["lines"]) == 3
    assert len(found["parallelResolutions"]) == 1 and not found["parallelChecks"]


def test_human_or_unresolved_lines_remain_in_the_review_drawing():
    layer = dict(lines=[axis("machine", 20), axis("human", 24, source="human")], apexes=[])
    assert model.resolve(layer, [pair((0, 1))], [[0.99, 0.01]], policy())["lines"] == layer["lines"]
    uncertain = model.resolve(layer, [pair((0, 1))], [[0.63, 0.42]], policy())
    assert uncertain["parallelChecks"][0]["lines"] == ["machine", "human"]


def test_roof_opening_and_an_intervening_measured_fold_protect_real_neighbours():
    img = Image.new("RGB", (95, 80), "#757575")
    a, b = axis("a", 21), axis("b", 30)
    lining = box(3, 5, 90, 72)
    slit = Polygon(lining.exterior.coords, [[(16, 24), (66, 24), (66, 27), (16, 27)]])
    for roof, rows in ((slit, [a, b]), (lining, [a, b, axis("separating", 25, "valley")])):
        f = model.Aerial(img, roof, 0.1)
        band = model.continuity.overlap(np.asarray(a["points"]), np.asarray(b["points"]), f.g)
        assert band is not None
        assert model.evidence(f, dict(lines=rows, apexes=[]), 0, 1, band) is None


def test_a_separate_photographed_or_connected_tail_survives_the_shared_interval():
    frame = model.Aerial(Image.new("RGB", (95, 80)), box(3, 5, 90, 72), 0.1)
    long = axis("long", 22, ends=(10, 80))
    short = axis("short", 26, ends=(10, 62))
    assert not model.eligible(frame, long, short, [0, 0.65], [], [], 0.74)
    assert model.eligible(frame, long, short, [0, 0], [], [], 0.74)
    assert not model.eligible(frame, long, axis("s", 26, ends=(10, 40)), [0, 0], [], [], 0.55)


def test_frozen_signed_cambridge_and_greenville_are_reproducible_from_the_native_aerial():
    from scripts.ml import scene_roof_network as scenes
    from scripts.ml.query_scene_folds import query

    source = Path("docs/mooroolbark-residential/parallel-folds-v15/human-edits.json")
    report = json.loads(source.read_bytes())
    wanted = {"house-30286", "house-25822"}
    selected = [r for r in report["roofs"] if r["scene"] in wanted]
    assert {r["scene"] for r in selected} == wanted
    for r in selected:
        directory = Path("data/scenes") / r["scene"]
        if (
            not (directory / "latest.json").is_file()
            or not (directory / (r["source"] + ".png")).is_file()
        ):
            pytest.skip("The locally registered Mooroolbark aerials are required for a live replay")
        snapshot = json.loads((directory / "latest.json").read_bytes())
        assert scenes.grid(snapshot)[1] == r["gsd"]
        live = query(
            Path("data"), r["scene"], r["object"], snapshot["model_signature"], distinct_folds=True
        )["modelRetrace"]
        assert live == r["after"]
        if r["scene"] == "house-30286":
            assert [r["review"]["closePairs"][side] for side in ("before", "after")] == [3, 0]
            assert {"recovered-valley-30", "wing-ridge-2", "detail-ridge-6"} <= {
                line["id"] for line in live["reviewCrests"]["lines"]
            }
        else:
            assert (
                r["review"]["valley"]["after"]["matched"]
                == r["review"]["valley"]["before"]["matched"]
                == 4
            )


def test_mismatched_parent_or_weights_cannot_supply_a_live_drawing():
    raw = model.REGISTRATION.read_bytes()
    prior = model.parent.REGISTRATION.read_bytes()
    card, w = model.registered(raw, prior)
    assert np.isfinite(w["value"]).all()
    with pytest.raises(ValueError):
        model.registered(raw, b"different preceding release")
    with pytest.raises(ValueError):
        model.registered(json.dumps({**card, "weights": "0" * 64}).encode(), prior)
