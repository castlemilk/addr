import hashlib
import json

import numpy as np
import pytest
from PIL import Image
from scripts.ml.experiments import local_refinement, score_refinement_candidate
from scripts.ml.pipeline import PipelineConfig
from scripts.ml.sam3 import Sam3Proposal
from scripts.ml.sam3_local import refine_proposal, square_crop
from scripts.ml.train_scene_proposals import FEATURE_SETS
from shapely.geometry import shape


def proposal(mask, score=.8):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    bounds = (xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h)
    return Sam3Proposal(mask, score, tuple(map(float, bounds)))


class PixelDetector:
    """The red channel marks an object, letting the test check exact image registration."""
    def __init__(self):
        self.sizes = []

    def encode_image(self, image):
        self.sizes.append(image.size)
        return np.asarray(image)[:, :, 0] > 0

    def proposals(self, features, prompt, image_size, **options):
        assert features.shape == image_size[::-1]
        assert prompt == 'tree canopy' and options == local_refinement.OPTIONS
        return [proposal(features)] if features.any() else []


def rgb(mask):
    return Image.fromarray(np.repeat((mask * 255).astype(np.uint8)[:, :, None], 3, axis=2))


@pytest.mark.parametrize('box,expected', [
    ((0, 0, 20, 10), (0, 0, 30, 30)),
    ((67, 52, 87, 59), (60, 30, 90, 60)),
    ((20, 19, 40, 29), (15, 9, 45, 39)),
])
def test_square_crop_has_exclusive_edges_and_keeps_the_seed(box, expected):
    assert square_crop(box, (90, 60), .25) == expected


def test_square_crop_rejects_invented_context_and_invalid_input():
    assert square_crop((0, 0, 71, 12), (90, 60), .15) is None
    assert square_crop((4, 4, 12, 12), (16, 16), .5) is None
    with pytest.raises(ValueError, match='bounds'):
        square_crop((0, 0, 91, 12), (90, 60), .15)
    with pytest.raises(ValueError, match='Padding'):
        square_crop((0, 0, 15, 12), (90, 60), float('nan'))


def test_local_mask_hole_and_box_are_restored_to_the_original_frame():
    truth = np.zeros((63, 92), bool)
    truth[35:53, 72:92] = True  # genuine right image edge
    truth[39:45, 79:83] = False
    seed = truth.copy()
    seed[34, 72:92] = True
    engine = PixelDetector()
    result, audit = refine_proposal(rgb(truth), proposal(seed), engine, 'tree canopy',
                                    padding=.25, **local_refinement.OPTIONS)
    assert audit['status'] == 'matched' and audit['crop_xyxy'][2] == 92
    assert engine.sizes == [(30, 30)]
    assert np.array_equal(result.mask, truth)
    assert result.box == pytest.approx(proposal(truth).box)
    assert seed[34, 72]  # input retained for the paired baseline


@pytest.mark.parametrize('case,reason', [('edge', 'crop_cut'), ('empty', 'no_local_match'), ('other', 'no_local_match')])
def test_missing_or_artificially_clipped_local_detection_falls_back(case, reason):
    seed = np.zeros((64, 64), bool)
    seed[20:40, 20:40] = True
    truth = np.zeros_like(seed)
    if case == 'edge':
        truth[10:40, 20:40] = True  # clipped at the internal top of the chip
    if case == 'other':
        truth[15:19, 25:30] = True
    original = proposal(seed)
    result, audit = refine_proposal(rgb(truth), original, PixelDetector(), 'tree canopy',
                                    padding=.25, **local_refinement.OPTIONS)
    assert result is original and audit['status'] == reason


def test_whole_scene_geometry_and_geojson_survive_a_frozen_pilot_and_retry(tmp_path, monkeypatch):
    mask = np.zeros((60, 90), bool)
    mask[18:42, 33:57] = True
    mask[25:35, 40:50] = False
    image_path = tmp_path / 'image.png'
    rgb(mask).save(image_path)
    reference = {'id': 'checked', 'kind': 'tree', 'ring': [[33, 18], [57, 18], [57, 42], [33, 42]],
                 'holes': [[[40, 25], [50, 25], [50, 35], [40, 35]]]}
    checked = {**reference, 'status': 'confirmed', 'geometry_reviewed': True}
    row = {'scene_id': 's1', 'image_path': 'image.png', 'image_width': 90, 'image_height': 60,
           'image_sha256': local_refinement.digest(image_path), 'centroid': {'lat': -37.8, 'lon': 145.3},
           'pixel_to_meters': [[.2, .05], [.01, -.25], [-5., 10.]], 'spatial_group': 'g1', 'split': 'val',
           'image_geography': {'status': 'verified'}, 'model_signature': 'original', 'prediction': [],
           'reference': [reference], 'review': {'reviewed_classes': ['tree'], 'objects': [checked],
                                                'model_signature': 'original', 'revision': 2}}
    encoded = json.dumps(row) + '\n'
    dataset_version = hashlib.sha256(encoded.encode()).hexdigest()[:16]
    layer = {**{k: row[k] for k in ('scene_id', 'image_sha256', 'spatial_group', 'model_signature')},
             'split': 'validation', 'revision': 2}
    (tmp_path / 'dataset.jsonl').write_text(encoded)
    (tmp_path / 'manifest.json').write_text(json.dumps({'version': dataset_version}))
    (tmp_path / 'tree-coco.json').write_text(json.dumps({'images': [{'scene_id': 's1'}]}))
    (tmp_path / 'evaluation.json').write_text(json.dumps({'dataset_version': dataset_version,
                                              'classes': [{'kind': 'tree', 'layers': [layer]}]}))
    engine = PixelDetector()
    monkeypatch.setattr(local_refinement, 'model_fingerprint', lambda path: {'detector': 'fixture'})
    monkeypatch.setattr(local_refinement, 'Sam3TextSegmenter', lambda *a, **kw: engine)
    args = (tmp_path, ['tree/validation'], tmp_path, tmp_path / 'out', tmp_path, .25)
    directory = local_refinement.run(*args)
    scores = json.loads((directory / 'report.json').read_text())['layers']['tree/validation']['scores']
    for arm in local_refinement.ARMS:
        assert scores[arm]['matched'] == 1 and scores[arm]['extra'] == scores[arm]['missed'] == 0
        assert scores[arm]['boundary_f1_per_reference']['0.25'] == pytest.approx(1.)
    features = json.loads((directory / 'map.geojson').read_text())['features']
    assert {f['properties']['arm'] for f in features} == set(local_refinement.ARMS)
    for feature in features:
        geometry = shape(feature['geometry'])
        assert geometry.is_valid and len(geometry.interiors) == 1
        assert geometry.centroid.x == pytest.approx(145.3, abs=.0002)
        assert geometry.centroid.y == pytest.approx(-37.8, abs=.0002)
    assert local_refinement.run(*args) == directory
    assert len(engine.sizes) == 2
    assert (tmp_path / 'dataset.jsonl').read_text() == encoded
    Image.new('RGB', (90, 60)).save(image_path)
    with pytest.raises(ValueError, match='Image hash mismatch'):
        local_refinement.run(*args)


def test_map_baselines_share_the_first_pass_and_restore_rectangular_native_coordinates():
    mask = np.zeros((70, 100), bool)
    mask[20:40, 60:80] = True
    image = rgb(mask)

    class EmptyFirstPass:
        calls = 0

        def segment(self, source):
            self.calls += 1
            assert source is image
            return np.zeros_like(mask)

    class HouseDetector:
        def proposals(self, features, prompt, size, threshold):
            assert features == ['original'] and prompt == 'house' and size == image.size
            return [proposal(mask)]

    first = EmptyFirstPass()
    frame = np.array([[0., .5], [.5, 0.], [1., -5.]])
    predictions, times = local_refinement.tile_baselines(image, frame, PipelineConfig(require_models=True),
                                first, HouseDetector(), ['original'], .01)
    assert first.calls == 1 and not predictions['map_a0_dino']
    (recovered,) = predictions['map_a1_dino_sam3']
    assert local_refinement.polygon(recovered).bounds == pytest.approx((60, 20, 80, 40))
    assert times['map_a1_dino_sam3'] >= .01
    with pytest.raises(ValueError, match='square ground pixels'):
        local_refinement.tile_baselines(image, frame * [1., 2.], PipelineConfig(), first, HouseDetector(), [], 0)


def test_frozen_filter_scores_native_masks_and_retains_the_detector_outline():
    names = FEATURE_SETS['image-context']
    model = {'feature_names': names, 'mean': [0.] * len(names), 'scale': [1.] * len(names),
             'weights': [-.75, 1., *([0.] * (len(names) - 1))], 'threshold': .5}
    image = Image.new('RGB', (60, 40), (70, 90, 120))
    frame = np.array([[0., .2], [-.2, 0.], [4., 5.]])
    objects = [
        {'id': 'keep', 'kind': 'solar_panel', 'score': .85, 'ring': [[0, 0], [20, 0], [20, 20], [0, 20]],
         'holes': [[[5, 5], [5, 10], [10, 10], [10, 5]]]},
        {'id': 'drop', 'kind': 'solar_panel', 'score': .65, 'ring': [[25, 10], [40, 10], [40, 30], [25, 30]]},
    ]
    original = json.dumps(objects)
    kept, values = score_refinement_candidate.filter_proposals(objects, image, frame, model)
    assert kept == objects[:1] and values['keep'] > .5 > values['drop']
    assert json.dumps(objects) == original
    assert score_refinement_candidate.filter_proposals([], image, frame, model) == ([], {})
