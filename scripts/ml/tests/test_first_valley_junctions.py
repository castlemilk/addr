import numpy as np
from scripts.ml import adjacent_crest_valleys as pairs
from scripts.ml import first_valley_junctions as valleys
from shapely.geometry import Polygon


def test_crest_pair_is_independent_of_endpoint_order_and_requires_parallel_runs():
    left = np.array([[2.0, 0.0], [2.0, 12.0]])
    right = np.array([[10.0, 0.0], [10.0, 12.0]])
    a, b, width = pairs.query_pair(right[::-1], left)
    native = (left + right) / 2
    assert width == 8.0
    assert np.array_equal(pairs.choose(a, b, [native[::-1]], 0.51, 0.15), native[::-1])
    assert pairs.choose(a, b, [left, right], 0.51, 0.15) is None
    assert pairs.query_pair(left, np.array([[2.0, 0.0], [14.0, 2.0]])) is None


def test_first_valley_preserves_reviewed_folds_and_single_planes():
    roof = Polygon([(0, 0), (80, 0), (80, 60), (0, 60)])
    base = dict(roofForm={"family": "pitched"}, source="aerial", lines=[])
    assert valleys.eligible(base, roof, 0.15)
    for graph in (
        dict(base, singlePlaneModel={"applied": True}),
        dict(base, geometry_reviewed=True),
        dict(base, lines=[{"kind": "ridge", "source": "human"}]),
        dict(base, lines=[{"kind": "valley"}]),
    ):
        assert not valleys.eligible(graph, roof, 0.15)
