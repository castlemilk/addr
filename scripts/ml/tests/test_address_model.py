import numpy as np
import pytest
from PIL import Image
from scripts.ml.experiments.address_model import (
    outline_metrics,
    photo_eaves,
    primary_roof,
    repeated_assembly,
    rotation_consensus,
    touches_seam,
)
from scripts.ml.experiments.address_pair import object_agreement, project_polygon
from scripts.ml.experiments.address_surface import closed_mesh
from scripts.ml.experiments.address_views import address_window, native_mask, proposal_from_mask
from scripts.ml.roof_attachment import supported_attachments
from scripts.ml.scene_evaluation import polygon
from shapely.geometry import Polygon, box

FRAME = [[.1, 0], [0, -.1], [0, 0]]
IMAGE = Image.new('RGB', (180, 160), (162, 78, 51))
LOT = box(4, 4, 150, 145)


def roof(poly, name):
    return {'id': name, 'ring': list(poly.exterior.coords)[:-1], 'holes': [list(h.coords)[:-1] for h in poly.interiors]}


@pytest.mark.parametrize('turns', range(4))
def test_rotated_rectangular_mask_restores_half_open_edge_pixels(turns):
    chip = np.zeros((5, 8), dtype=bool)
    chip[1:3, 0] = chip[4, 7] = True
    native = native_mask(np.rot90(chip, turns), turns, (3, 2, 11, 7), (15, 10))
    expected = np.zeros((10, 15), dtype=bool)
    expected[2:7, 3:11] = chip
    assert np.array_equal(expected, native)
    assert proposal_from_mask(native, .6).box == pytest.approx((3/15, 3/10, 11/15, 7/10))


def test_ground_window_clamps_to_image_and_only_internal_seams_count():
    assert address_window((180, 160), (2, 158), FRAME, 5) == (0, 110, 50, 160)
    with pytest.raises(ValueError):
        address_window((180, 160), (181, 5), FRAME, 5)
    with pytest.raises(ValueError):
        address_window((180, 160), (4, 5), [[.2, 0], [0, -.1], [0, 0]], 5)
    assert touches_seam(roof(box(3, 115, 50, 145), 'a'), (0, 110, 50, 160), IMAGE.size)
    assert not touches_seam(roof(box(0, 120, 38, 160), 'a'), (0, 110, 50, 160), IMAGE.size)


def test_rotation_vote_matches_each_instance_once_and_handles_ties():
    mask = np.zeros((12, 14), bool)
    mask[2:10, 1:9] = True
    shift = mask.copy()
    shift[2:4, 8] = False
    a, b = [proposal_from_mask(m, .67) for m in (mask, shift)]
    output, audit = rotation_consensus([[a,b], [b], [b], []])
    assert [v['supporting_views'] for v in audit] == [1,3]
    assert output[0] is a and np.array_equal(output[1].mask, shift)
    output, _ = rotation_consensus([[a],[b],[a],[b]])
    assert np.array_equal(output[0].mask, shift)
    assert rotation_consensus([[],[],[],[]]) == ([],[])


def test_selects_largest_substantially_on_lot_and_scores_miss_as_zero():
    small = roof(box(8, 8, 40, 60), 'shed')
    main = roof(box(35, 40, 96, 104), 'main')
    neighbour = roof(box(145, 5, 310, 154), 'neighbour')
    assert primary_roof([small, neighbour, main], LOT) is main
    assert primary_roof([neighbour], LOT) is None
    score = outline_metrics(None, polygon(main), {'pixel_to_meters': FRAME})
    assert score['iou'] == 0 and score['omitted_m2'] == pytest.approx(39.04)
    border = roof(box(0, 0, 20, 25), 'clipped')
    obj, audit = photo_eaves(border, IMAGE, {'pixel_to_meters': FRAME})
    assert obj is border and audit['decision'] == 'insufficient_surround'


def test_joins_corroborated_garage_across_small_gap_and_preserves_courtyard():
    hole = box(36, 37, 47, 53)
    main = roof(Polygon(box(20, 20, 100, 80).exterior, [hole.exterior]), 'primary')
    garage = roof(box(100.4, 38, 127, 64), 'garage')
    dino = roof(box(19, 19, 130, 82), 'combined')
    joined, decisions = supported_attachments(main, [main, garage], [dino], LOT, IMAGE, FRAME)
    result = polygon(joined)
    assert [r['decision'] for r in decisions] == ['joined']
    assert decisions[0]['bridge_m2'] <= 1.25
    assert result.covers(polygon(garage)) and result.covers(polygon(main))
    assert len(result.interiors) == 1 and result.intersection(hole).area == 0


def test_material_independent_witness_lot_and_physical_contact_veto_false_joins():
    main = roof(box(20, 20, 100, 80), 'main')
    part = roof(box(100.5, 38, 127, 64), 'part')
    whole = roof(box(20, 20, 130, 80), 'witness')
    pixels = np.asarray(IMAGE).copy()
    pixels[:, 100:] = [235, 224, 211]
    result, audit = supported_attachments(main, [part], [whole], LOT, Image.fromarray(pixels), FRAME)
    assert result is main and audit[0]['decision'] == 'different_material'
    for witness, lot, wing in (([main, part], LOT, part), ([], LOT, part), ([whole], box(4, 4, 101, 145), part),
                               ([whole], LOT, roof(box(104, 38, 136, 64), 'distant'))):
        result, _ = supported_attachments(main, [wing], witness, lot, IMAGE, FRAME)
        assert result is main
    courtyard = roof(Polygon(box(20, 20, 100, 80).exterior, [box(45, 30, 75, 70).exterior]), 'main')
    infill = roof(box(50, 31, 74, 66), 'inside')
    result, audit = supported_attachments(courtyard, [infill], [whole], LOT, IMAGE, FRAME)
    assert result is courtyard and audit[0]['decision'] == 'opening_conflict'


def test_rotation_refit_requires_the_same_attached_roof_sections(monkeypatch):
    main = roof(box(20, 20, 100, 80), 'main')
    wing = roof(box(100.4, 38, 127, 64), 'garage')
    witness = roof(box(18, 18, 132, 82), 'dino')
    case = {'crop': (0, 0, *IMAGE.size), 'scene': {'pixel_to_meters': FRAME}}
    buildings = [main, wing]
    base, joins = supported_attachments(main, buildings, [witness], LOT, IMAGE, FRAME)
    core = roof(box(18.5, 20, 100, 80), 'rotated')
    same_wing = roof(box(100.4, 38, 126, 64), 'rotated-garage')
    def compare(rotated, decisions=joins):
        monkeypatch.setattr('scripts.ml.experiments.address_model.scene_objects', lambda *args: rotated)
        return repeated_assembly(main, base, decisions, buildings, [], [witness], LOT, IMAGE, case)
    improved, audit = compare([core, same_wing])
    assert audit['decision'] == 'repeated_join' and polygon(improved).covers(polygon(same_wing))
    assert audit['max_shift_m'] < 1.25
    different_wing = roof(box(100.4, 20, 130, 44), 'other-side')
    retained, audit = compare([core, different_wing])
    assert retained is base and audit['decision'] == 'attachments_differ'
    retained, audit = compare([core, same_wing], [])
    assert retained is base and audit['decision'] == 'no_prior_attachment'


def test_registration_projects_holes_and_translation_in_the_correct_direction():
    matrix = np.array([[1.02, -.07, 9.2],[.12, .99, -4.3],[0., 0., 1.]])
    original = Polygon(box(3, 9, 43, 37).exterior, [box(8, 12, 16, 20).exterior])
    target = project_polygon(original, matrix)
    assert target.exterior.coords[0] == pytest.approx((matrix @ [*original.exterior.coords[0], 1])[:2])
    assert project_polygon(target, np.linalg.inv(matrix)).symmetric_difference(original).area < 1e-9


def test_cross_view_objects_need_overlap_local_support_and_independent_filter_acceptance():
    def obj(shape, key, kept=True):
        return {**roof(shape, key), 'lot_fraction': 1., 'roof_fraction': 0., 'kept': kept}
    a = obj(box(2, 2, 8, 9), 'wide')
    b = obj(box(12, 2, 18, 9), 'close')
    other = obj(box(12, 2, 16.5, 9), 'duplicate')
    same = {'trees':[a], 'solar':[a]}
    second = {'trees':[b,other], 'solar':[{**b, 'kept':False}]}
    inverse = np.array([[1.,0.,-10],[0.,1.,0.],[0.,0.,1.]])
    support = np.ones((15, 30), bool)
    answer = object_agreement(same, second, inverse, support)
    assert answer['trees']['matches'] == [{'primary':'wide','other':'close','iou':1.,'both_on_lot':True,'both_on_roof':False}]
    assert not answer['solar']['matches']
    support[:, :7] = False
    assert not object_agreement(same, second, inverse, support)['trees']['matches']


def test_closed_export_nodes_a_t_junction_and_uses_actual_gable_end_heights():
    def face(xy):
        return {'ring_meters':xy, 'ring_z':[3+min(x,8-x)/2 for x,y in xy]}
    parts = [face([(0,0),(4,0),(4,10),(0,10)]),face([(4,0),(8,0),(8,5),(4,5)]),
             face([(4,5),(8,5),(8,10),(4,10)])]
    footprint = Polygon([(0,0),(.73,0),(8,0),(8,10),(0,10)])
    mesh = closed_mesh(parts, footprint)
    assert mesh['closed'] and len(mesh['faces']['walls']) >= 12
    assert any(v == [4.,0.,5.] for v in mesh['vertices'])
    with pytest.raises(ValueError, match='open'):
        closed_mesh(parts[:-1], box(0,0,8,10))
