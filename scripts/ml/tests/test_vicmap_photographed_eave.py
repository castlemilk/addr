import numpy as np
from PIL import Image, ImageDraw
from scripts.ml import vicmap_photographed_eave as eave
from scripts.ml.training.learn_photographed_eave import choose
from shapely.geometry import Polygon


def case():
    # Pixel y=100 is the mapped edge. The exposed gutter really ends at y=105.
    im = Image.new("RGB", (132, 128), (30, 36, 33))
    draw = ImageDraw.Draw(im)
    draw.rectangle((12, 14, 116, 105), fill=(146, 144, 140))
    draw.rectangle((12, 14, 60, 105), fill=(99, 99, 96))
    draw.ellipse((40, 81, 59, 110), fill=(40, 100, 46))
    roof = Polygon([(12, 14), (116, 14), (116, 100), (78, 100), (59, 81), (12, 78)])
    line = dict(kind="ridge", points=[[60, 22], [60, 80]])
    return eave.Frame(im, roof, 0.10), line


def test_parallel_eave_is_registered_to_the_exposed_pixels_and_meets_the_crest():
    f, line = case()
    proposals = f.proposals([line], 0, 1)
    measured = next(q for q in proposals if q["mode"] == "photographed")
    actual = np.array(measured["eavePixels"])
    assert np.allclose(measured["tip"], [60, 105.5], atol=1.0)
    assert (
        abs(np.linalg.det(np.stack([actual[1] - actual[0], np.array(measured["tip"]) - actual[0]])))
        < 1e-6
    )
    assert measured["alignedFraction"] > 0.75 and measured["photoOffsetM"] > 0.34
    for q in proposals:
        q["probability"] = 0.98
    selected = choose(proposals, {"minimum": 0.8, "edgeGain": 0.08, "stopMargin": 0.1})
    assert selected["mode"] == "photographed"


def test_live_topology_stops_the_ray_at_a_junction_or_courtyard():
    f, line = case()
    crossing = dict(kind="ridge", points=[[43, 88], [77, 88]])
    assert f.proposals([line, crossing], 0, 1) == []
    fan = [dict(kind="hip", points=[[60, 80], [x, 72]]) for x in (51, 69)]
    assert not f.proposals([line, *fan], 0, 1)
    f.roof = Polygon(f.roof.exterior.coords, [[(5.9, 8.13), (6.1, 8.13), (6.1, 8.26), (5.9, 8.26)]])
    assert not f.proposals([line], 0, 1)


def test_true_stop_and_low_model_support_override_a_geometric_continuation():
    op = dict(edge=1, mode="mapped", probability=0.9, oldFlankContrast=0.30, newFlankContrast=0.06)
    rule = dict(minimum=0.8, edgeGain=0.05, stopMargin=0.07)
    assert choose([op], rule) is None
    assert choose([dict(op, probability=0.3, oldFlankContrast=0)], rule) is None
