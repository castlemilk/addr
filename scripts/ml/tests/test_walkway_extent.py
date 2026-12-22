from copy import deepcopy

import pytest
from shapely.geometry import LineString, Point, box

from scripts.ml import fieldwork_review as fw
from scripts.ml.experiments.roof_benchmark.frontage_reference import blind_trace_agreement
from scripts.ml.experiments.roof_benchmark.walkway_extent import landing_leg, strip_to_centreline


def test_walkway_stress_case_keeps_collinear_nodes_and_excludes_the_shop():
    plan_metres = lambda g: g
    walk = LineString([(-6, 0), (-2, 0), (-2, 2), (-2, 5)])
    top = Point(-2, 5)
    leg = landing_leg(walk, top, plan_metres)
    assert leg.equals(landing_leg(LineString(list(walk.coords)[::-1]), top, plan_metres))
    shop = box(0, -1, 6, 7)
    strip, widths = strip_to_centreline(shop, leg, plan_metres)
    assert widths == [2, 2]
    assert strip.area == 10 and shop.intersection(strip).area == 0
    with pytest.raises(ValueError, match='endpoint'):
        landing_leg(walk, Point(-2, 4), plan_metres)
    with pytest.raises(ValueError, match='corner'):
        strip_to_centreline(shop, LineString([(-2, -2), (-2, 3)]), plan_metres)


def test_completed_roof_uses_only_the_ai_geometry_beyond_the_human_window():
    def ring(geom):
        return {'ring': [list(xy) for xy in geom.exterior.coords]}

    half = ring(box(0, 0, 5, 10))
    full = ring(box(0, 0, 10, 10))
    case = {'reviewItem': 'blank', 'origin': 'test', 'project': 'sample',
            'frame': {'width': 10, 'height': 10, 'imageSha256': 'image'},
            'traces': dict(archived=half, incumbent=full, after=full, terra=full, astra=full),
            'historicalCropXYXY': [0, 0, 5, 10], 'baselines': {'historicalEditedItem': {'itemId': 'old', 'revision': 3}}}
    receipt = {'itemId': 'blank', 'origin': 'test', 'projectId': 'sample', 'document': {
        'id': 'blank', 'source': {'image': {'sha256': 'image'}}, 'annotations': [],
        'metadata': {'addr': {'family': fw.FRONTAGE_REFERENCE_FAMILY, 'benchmarkSha256': fw.sha256(fw.canonical(case)),
                              'trainingEligible': False, 'crop': {'fullFrame': True}}}}}
    historical = {'referenceItem': 'old', 'humanEvent': {'origin': 'test', 'projectId': 'sample', 'revision': 3,
                  'actor': 'workspace', 'humanRevision': 2, 'cursor': '7'}, 'historicalCropInSourceXYXY': [0, 0, 5, 10],
                  'referencePixelRing': ring(box(0, 0, 4, 10)), 'metrics': {k: {'cropLimitedIoU': 0.8} for k in case['traces']}}
    result = blind_trace_agreement(case, receipt, historical)
    assert result['trainingEligible'] is False and 'scores' not in result
    assert result['candidateIoUByBlindReference']['terra']['after'] == 1
    completion = result['partialHumanEditWithAICompletion']['estimatesByOutsideSource']['terra']
    assert completion['after'] == pytest.approx(0.9) and completion['archived'] == pytest.approx(0.4)
    assert completion['shareOfReferenceAreaFromHumanCrop'] == pytest.approx(4 / 9)
    wrong_frame = deepcopy(historical)
    wrong_frame['historicalCropInSourceXYXY'] = [0, 0, 6, 10]
    with pytest.raises(ValueError, match='bound'):
        blind_trace_agreement(case, receipt, wrong_frame)
