import copy
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from scripts.ml.harnessing.casetools import CaseTools
from scripts.ml.roof_eave_junctions import eave_junctions
from scripts.ml.scene_self_review import audit_object

STEPPED = [(10, 65), (10, 35), (28, 35), (28, 24), (40, 24), (40, 11), (72, 11), (72, 65)]
MAIN = [(10, 65), (10, 35), (40, 35), (40, 11), (72, 11), (72, 65)]


def photo(ring):
    image = Image.new('RGB', (85, 80), '#d4cfbe')
    ImageDraw.Draw(image).polygon(ring, fill='#51483e')
    return image


@pytest.mark.parametrize('ring', [STEPPED, STEPPED[::-1], STEPPED[3:]+STEPPED[:3], STEPPED+[STEPPED[0]]])
def test_finds_both_eaves_and_returns_an_inspectable_edge_in_either_winding(ring):
    [lead] = eave_junctions(photo(MAIN), {'ring': ring})
    assert lead['junction_pixels'] == [40, 35]
    assert ring[lead['edge_index']] == (28, 24)
    assert {ring[i] for i in lead['step_vertices']} == {(28, 35), (28, 24), (40, 24)}


def test_requires_both_image_transitions_and_preserves_an_interior_gap():
    assert not eave_junctions(photo(STEPPED), {'ring': STEPPED})
    assert not eave_junctions(photo(MAIN), {'ring': MAIN})
    image = photo(MAIN)
    ImageDraw.Draw(image).rectangle((36, 23, 44, 36), fill='#51483e')
    assert not eave_junctions(image, {'ring': STEPPED})
    assert not eave_junctions(photo(MAIN), {'ring': STEPPED, 'holes': [[(31, 27), (33, 27), (33, 29), (31, 29)]]})
    assert not eave_junctions(photo(MAIN).crop((0, 0, 39, 80)), {'ring': STEPPED})


def test_batch_audit_reports_the_join_without_rewriting_the_roof():
    obj = {'id': 'roof', 'kind': 'building', 'ring': STEPPED}
    original = copy.deepcopy(obj)
    frame = {'image_width': 85, 'image_height': 80, 'pixel_to_meters': [[1, 0], [0, 1], [0, 0]]}
    packet = audit_object(obj, frame, photo(MAIN))
    assert any(i['code'] == 'eave_junction' and i['severity'] == 'review' for i in packet['issues'])
    assert packet['eave_junctions'][0]['junction_pixels'] == [40, 35]
    assert obj == original


def test_registered_photo_flags_the_reported_corner_and_clears_on_its_preview(tmp_path):
    tests = Path(__file__).parent
    fixture = json.loads((tests/'fixtures/mooroolbark-northwest-eave.json').read_text())
    sha = fixture['image_sha256']
    image = tests.parents[2]/'data/scenes'/fixture['scene']/(sha+'.png')
    if not image.is_file():
        pytest.skip('Registered Mooroolbark source imagery is unavailable here')
    assert hashlib.sha256(image.read_bytes()).hexdigest() == sha
    with Image.open(image) as original:
        width, height = original.size
    before = {'ring': fixture['previous_ring'], 'holes': []}
    after = {'ring': fixture['corrected_ring'], 'holes': []}
    case = {'case_id': fixture['previous_item'], 'scene_id': fixture['scene'], 'object_id': 'dwelling-1',
            'task': 'outline', 'kind': 'building', 'image': str(image), 'image_sha256': sha,
            'source_frame': {'image_width': width, 'image_height': height}, 'start_outline_pixels': before}
    (tmp_path/'case.json').write_text(json.dumps(case))
    tools = CaseTools(tmp_path, tmp_path/'run')
    target = (case['scene_id'], case['object_id'])
    left, top, right, bottom = fixture['window']

    def in_window(packet):
        return [lead for lead in packet['eave_junctions']
                if left <= lead['junction_pixels'][0] <= right and top <= lead['junction_pixels'][1] <= bottom]

    [lead] = in_window(tools.inspect(*target, roof=True))
    detail = tools.inspect(*target, edge_index=lead['edge_index'], roof=True)
    assert detail['render']['selected_outer_edge_index'] == lead['edge_index']
    assert detail['eave_junctions'] == [lead]
    x, y = lead['junction_pixels']
    x0, y0, x1, y1 = detail['render']['crop_box_pixels']
    assert x0 < x < x1 and y0 < y < y1
    preview = tools.preview(*target, after, roof=True)
    assert not in_window(tools.inspect(*target, preview_id=preview['preview_id'], roof=True))
    assert tools.feedback(*target, roof=True)['outline_pixels'] == before
