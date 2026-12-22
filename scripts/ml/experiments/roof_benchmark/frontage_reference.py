"""Score frozen full-frontage outlines against a separately drawn human Fieldwork reference."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

from ... import fieldwork_review as fw
from ...harnessing.judge import _mask
from ...training.metrics import boundary_f_score
from .review_learning import checked_receipt, human_event


def read(path):
    return json.loads(Path(path).read_bytes())


def blind_trace_agreement(case, receipt, historical=None):
    """Compare roof candidates with the two frozen first-pass AI traces across the whole evaluation frame."""
    original = receipt['document']
    meta = original['metadata']['addr']
    frame = case['frame']
    if not (receipt['itemId'] == original['id'] == case['reviewItem'] and receipt['origin'] == case['origin']
            and receipt['projectId'] == case['project'] and meta['family'] == fw.FRONTAGE_REFERENCE_FAMILY
            and meta['benchmarkSha256'] == fw.sha256(fw.canonical(case)) and meta['trainingEligible'] is False
            and meta['crop']['fullFrame'] and not original.get('annotations')
            and original['source']['image']['sha256'] == frame['imageSha256']):
        raise ValueError('The blind comparison requires the matching frozen full-width review')
    extent = box(0, 0, frame['width'], frame['height'])
    shapes = {}
    for name in ('archived', 'incumbent', 'after', 'terra', 'astra'):
        if name not in case['traces']:
            raise ValueError('Missing frozen comparison trace for ' + name)
        trace = case['traces'][name]
        candidate = Polygon(trace['ring'], trace.get('holes') or [])
        if not candidate.is_valid or candidate.is_empty or not extent.covers(candidate):
            raise ValueError('Invalid frozen outline for ' + name)
        shapes[name] = candidate

    def iou(a, b):
        return a.intersection(b).area / a.union(b).area

    def compare(reference):
        values = {name: iou(shapes[name], reference) for name in ('archived', 'incumbent', 'after')}
        return {**values, 'archiveToRetainedPoints': 100 * (values['after'] - values['archived']),
                'currentRoundPoints': 100 * (values['after'] - values['incumbent'])}

    comparisons = {ref: compare(shapes[ref]) for ref in ('terra', 'astra')}
    result = {'kind': 'full-width AI trace agreement', 'trainingEligible': False, 'reviewItem': case['reviewItem'],
              'frozenCaseSha256': meta['benchmarkSha256'], 'imageSha256': frame['imageSha256'],
              'candidateIoUByBlindReference': comparisons, 'reviewerToReviewerIoU': iou(shapes['terra'], shapes['astra'])}
    if historical is None:
        return result
    event = historical['humanEvent']
    source = case['baselines']['historicalEditedItem']
    if not (historical['referenceItem'] == source['itemId'] and event['revision'] == source['revision']
            and event['origin'] == case['origin'] and event['projectId'] == case['project']
            and event['actor'] in fw.SHARED_ACTORS and 0 < event['humanRevision'] <= event['revision']
            and historical['historicalCropInSourceXYXY'] == case['historicalCropXYXY']):
        raise ValueError('The historical edit is not bound to this crop and frozen case')
    window = box(*case['historicalCropXYXY'])
    ring = historical['referencePixelRing']
    human = Polygon(ring['ring'], ring.get('holes') or [])
    if not (extent.covers(window) and human.is_valid and human.area > 0 and window.buffer(1e-6).covers(human)):
        raise ValueError('Invalid or misplaced historical edit')
    human = human.intersection(window)
    for name, polygon in shapes.items():
        if not math.isclose(iou(polygon.intersection(window), human), historical['metrics'][name]['cropLimitedIoU'], abs_tol=1e-8):
            raise ValueError('Historical crop overlap failed to reproduce for ' + name)
    estimates = {}
    for ref in ('terra', 'astra'):
        completed = human.union(shapes[ref].difference(window))
        estimates[ref] = {**compare(completed),
                          'shareOfReferenceAreaFromHumanCrop': human.area / completed.area}
    result['partialHumanEditWithAICompletion'] = {
        'scope': 'The historical corner edit is treated as the reference throughout its editor window. Each blind trace supplies only the area outside that window.',
        'humanSourceItem': source['itemId'], 'historicalHumanChange': event['cursor'], 'referenceWindowXYXY': list(window.bounds),
        'estimatesByOutsideSource': estimates,
    }
    return result


def score(case, export, receipt):
    item_id = case['reviewItem']
    rows = [r for r in export['references'] if r['itemId'] == item_id]
    if len(rows) != 1 or (export['origin'], export['projectId']) != (case['origin'], case['project']):
        raise ValueError('Missing or mismatched Fieldwork export for ' + item_id)
    row = rows[0]
    doc, base = row['document'], receipt['document']
    meta = base['metadata']['addr']
    frame = case['frame']
    w, h, pitch = frame['width'], frame['height'], frame['metresPerPixel']
    crop = meta['crop']
    if not (receipt['itemId'] == base['id'] == doc['id'] == item_id
            and receipt['origin'] == case['origin'] and receipt['projectId'] == doc['projectId'] == base['projectId'] == case['project']
            and receipt['revision'] == base['revision'] == row['receiptRevision'] and not base.get('annotations')
            and meta['family'] == fw.FRONTAGE_REFERENCE_FAMILY and meta['trainingEligible'] is False
            and meta['benchmarkSha256'] == fw.sha256(fw.canonical(case))
            and meta['sceneId'] == frame['scene'] and meta['base']['modelSignature'] == frame['modelSignature']
            and meta['base']['imageSha256'] == crop['sourceImageSha256'] == base['source']['image']['sha256'] == frame['imageSha256']
            and crop['fullFrame'] and (crop['x0'], crop['y0'], crop['width'], crop['height']) == (0, 0, w, h)
            and (crop['sourceWidth'], crop['sourceHeight']) == (w, h) and math.isfinite(pitch) and pitch > 0):
        raise ValueError('Freeze, source image or publication receipt mismatch')
    result = {'itemId': item_id, 'referenceRevision': None, 'exportCursor': export['cursor'],
              'status': 'awaiting full-width human review', 'scores': None, 'deltaPoints': None}
    if not fw._same(doc.get('source'), base['source']) or not fw._same(doc.get('metadata'), base['metadata']):
        raise ValueError('Source or reference scope changed after publication')
    if not doc.get('annotations') and doc.get('status') == 'unreviewed':
        return result
    event = row['fieldwork']
    if not (human_event(row, export['cursor'], case['origin'], include_signed_in_users=True) and row['lastEventMatches']
            and base['revision'] < event['humanRevision'] <= event['revision'] == doc['revision']):
        return {**result, 'status': 'awaiting a verified human save'}
    # The initial item explains this line in a sentence. Only the reviewer can add the standalone attestation.
    attested = any(line.strip().casefold().rstrip('.!') == 'both ends checked' for line in doc.get('notes', '').splitlines())
    if doc['status'] != 'approved' or not attested or not doc.get('annotations'):
        return {**result, 'status': 'awaiting completed roof drawing and confirmation of both ends'}
    extent = box(0, 0, w, h)
    polygons = []
    for mark in doc['annotations']:
        addr = mark.get('properties', {}).get('addr', {})
        edit = addr.get('overrides', {})
        if edit.get('status') == 'rejected':
            continue  # The editor retains discarded sketches as rejected objects.
        if not (addr.get('objectId') == mark['id'] and edit.get('source') == 'fieldwork-user-feedback'
                and edit.get('status') == 'confirmed' and edit.get('geometry_reviewed') is True
                and not edit.get('review_issues') and edit.get('visibility') in (None, '', 'full')
                and mark.get('geometry', {}).get('type') == 'Polygon' and edit.get('ring')):
            return {**result, 'status': 'awaiting checked human geometry for every part'}
        pixels = affine_transform(shape(mark['geometry']), [w, 0, 0, h, 0, 0])
        saved = Polygon(edit['ring'], edit.get('holes') or [])
        if (not pixels.is_valid or pixels.is_empty or not extent.covers(pixels) or not saved.is_valid
                or not pixels.equals_exact(saved, 1e-5)):
            return {**result, 'status': 'human geometry needs a source-frame check'}
        polygons.append(pixels)
    if not polygons:
        return {**result, 'status': 'awaiting checked human geometry'}
    reference = unary_union(polygons)
    lot = shape(case['registeredLotPixels'])
    if lot.is_empty or not lot.is_valid or not extent.covers(lot):
        raise ValueError('Registered lot is outside the comparison frame')
    scores = {}
    canvas = (0, 0, w, h)
    truth = _mask(reference, canvas)
    for name, trace in case['traces'].items():
        candidate = Polygon(trace['ring'], trace.get('holes') or [])
        if candidate.is_empty or not candidate.is_valid or not extent.covers(candidate):
            raise ValueError('Invalid frozen outline for ' + name)
        iou = reference.intersection(candidate).area / reference.union(candidate).area
        edges = boundary_f_score(_mask(candidate, canvas), truth, pitch, case['boundaryToleranceMetres'])
        scores[name] = {'iou': iou, 'boundaryF': edges['boundary_f'],
                        'frontageWithinLotM2': candidate.intersection(lot).area * pitch**2}
    delta = {}
    for name, (before, after) in case['comparisons'].items():
        delta[name] = {k: 100 * (scores[after][k] - scores[before][k]) for k in ('iou', 'boundaryF')}
    return {**result, 'status': 'scored against full-width human edit', 'referenceRevision': event['humanRevision'],
            'referenceChange': event['cursor'], 'scores': scores, 'deltaPoints': delta,
            'humanFrontageWithinLotM2': reference.intersection(lot).area * pitch**2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--export', type=Path, help='A frontage-references file from the normal Fieldwork pull')
    source.add_argument('--refresh', action='store_true', help='Read the latest human edits directly from Fieldwork')
    source.add_argument('--blind-agreement', action='store_true', help='Measure full-width overlap with the frozen Terra and Astra traces')
    parser.add_argument('--receipts', type=Path)
    args = parser.parse_args()
    case = read(args.case)
    folder = args.receipts or fw._default_dir(case['project']) / 'review' / 'items'
    receipt = checked_receipt(folder, case['reviewItem'], case['origin'])
    if args.blind_agreement:
        historical = None
        if 'benchmarkSource' in case:
            source_file = args.case.with_name(case['benchmarkSource']['file'])
            if fw.sha_file(source_file) != case['benchmarkSource']['sha256']:
                raise ValueError('The published historical comparison has changed')
            historical = read(source_file)['scoreAgainstEditedFrontage']
        print(json.dumps(blind_trace_agreement(case, receipt, historical), indent=2))
        return
    if args.refresh:
        with TemporaryDirectory() as folder_out:
            pulled = fw.pull(project=case['project'], url=case['origin'], directory=folder.parent.parent, out=folder_out)
            export = read(pulled['files']['frontages'])
    else:
        export = read(args.export)
    print(json.dumps(score(case, export, receipt), indent=2))


if __name__ == '__main__':
    main()
