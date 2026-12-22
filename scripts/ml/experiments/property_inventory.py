"""Export the parcel and visible objects for one address in a frozen capture, including neighbouring captures."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

from shapely.geometry import Point, box, mapping, shape
from shapely.ops import transform, unary_union

from .. import scene_lot_tags as lots
from ..scene_addresses import image_projection
from ..scene_batch import signature
from ..scene_self_review import validate_id
from .fieldwork_grounds import read_ground_features


def feature(role, identity, geometry, **properties):
    return {'type': 'Feature', 'id': identity, 'geometry': mapping(geometry), 'properties': {'role': role, **properties}}


def inventory(scene, objects, parcels, seed, *, layer, revision=None, fieldwork=None):
    """Keep whole source outlines and measured relationships. A pin on a stack cannot select one unit."""
    frame = box(0, 0, scene['image_width'], scene['image_height'])
    groups = lots.parcel_groups(scene, parcels)
    context = lots.address_context(groups, seed, frame)
    candidates = {p['pfi'] for p in context.get('candidates', [])}
    subject = [g for g in groups if any(p['pfi'] in candidates for p in g['lots'])]
    parcel_records = {str(f['properties'].get('pfi')): f['properties'] for f in (parcels or {}).get('features', [])}
    unproject = lots.inverse_projection(scene)
    features = []
    if seed.get('point'):
        features.append(feature('address_point', f"address-{seed['address_id']}", transform(unproject, Point(seed['point'])),
                                address_id=seed['address_id'], source='G-NAF'))
    for group in subject:
        for member in group['lots']:
            record = parcel_records[member['pfi']]
            features.append(feature('candidate_parcel', 'parcel-'+member['pfi'], group['geometry'], **member,
                                    spi=record.get('spi'), horizontal_uncertainty_m=record.get('horizontal_uncertainty_m'),
                                    geometry_record_created=record.get('geometry_record_created'),
                                    same_footprint=[p['pfi'] for p in group['lots']],
                                    fraction_in_image=round(lots._share(group['polygon'], frame), 4)))
    subject_geometry = unary_union([g['polygon'] for g in subject])
    target = {g['key'] for g in subject}
    tags, _ = lots.analyse({**scene, 'objects': objects}, parcels, seed=seed)
    counts = {}
    for obj in objects:
        if obj.get('status') in lots.DEAD_STATUSES:
            continue
        tag = tags[obj['id']]
        overlaps = [p for p in tag['lots'] if p['key'] in target]
        saved_link = obj.get('address_id')
        if not overlaps and saved_link != seed['address_id']:
            continue
        if not tag['area_m2']:
            continue
        polygon = lots._pixel_polygon(obj)
        fraction = lots._share(polygon, subject_geometry)
        hit = bool(overlaps)
        if context['lot'] is None:
            relation = 'candidate_parcels' if hit else 'saved_address_link_only'
        elif not hit:
            relation = 'saved_address_link_only'
        else:
            relation = 'at_least_98pct_inside' if fraction >= .98 else 'crosses_boundary'
        kind = obj['kind']
        tally = counts.setdefault(kind, Counter())
        tally['outline_overlap'] += hit
        tally['centre_inside'] += subject_geometry.covers(polygon.centroid)
        tally['dominant_group'] += bool(tag['lots'] and tag['lots'][0]['key'] in target)
        tally[relation] += 1
        memberships = []
        for part in tag['lots']:
            members = part.get('parcel_members') or [{k: part[k] for k in ('pfi', 'lot', 'plan')}]
            memberships.append({'parcels': members, 'fraction': part['share']})
        link = '/scenes?' + urlencode({'scene': scene['id'], 'object': obj['id'], 'kind': kind, 'status': 'all',
                                        'layer': layer, 'address': seed['address_id']})
        features.append(feature('observed_outline', f"{scene['id']}/{obj['id']}", transform(unproject, polygon),
                                scene_id=scene['id'], object_id=obj['id'], kind=kind, vegetation_type=obj.get('vegetation_type'),
                                saved_address_id=saved_link, relation=relation, parcel_fractions=memberships,
                                subject_fraction=round(fraction, 4), observed_area_m2=tag['area_m2'],
                                overlap_area_m2=round(fraction * tag['area_m2'], 2), frame_cut='frame_cut' in tag['flags'],
                                geometry_status=obj.get('status'), outline_sha256=signature([obj['ring'], obj.get('holes', [])]),
                                review_url=link))
    region = scene.get('region') or {}
    evidence = {'subject_address_id': seed['address_id'], 'subject_address': seed['title'],
                'capture_address_id': scene.get('address_id'), 'scene_id': scene['id'], 'registration': lots.registration(scene),
                'imagery_provider': region.get('provider'), 'imagery_acquisition_date': region.get('imagery_date'),
                'native_meters_per_pixel': region.get('native_meters_per_pixel'),
                'parcel_dataset': (parcels or {}).get('source'), 'parcel_retrieved_at': (parcels or {}).get('retrieved_at'),
                'image_sha256': scene['image_sha256'], 'model_signature': scene['model_signature'],
                'pixel_to_meters': scene['pixel_to_meters'], 'centroid': scene['centroid'], 'layer': layer,
                'review_revision': revision, 'lookup': {k: v for k, v in context.items() if k != 'group_key'},
                'subject_footprints': len(subject), 'source_layer_sha256': signature(objects),
                'min_observed_outline_share': lots.DESIGN['lot_share_min'], 'counts': counts,
                'class_scans': {k: v.get('status') for k, v in (scene.get('scans') or {}).items()},
                'unassessed': ['garden_bed', 'fence_line', 'tree_trunk_location', 'private_unit_rights']}
    if fieldwork is not None:
        drawings, matched = read_ground_features(fieldwork, scene, groups, candidates)
        features.extend(drawings)
        kinds = Counter(f['properties']['kind'] for f in drawings)
        evidence['fieldwork'] = {'project': fieldwork['project']['id'], 'cursor': fieldwork.get('cursor'),
                                 'matching_image_items': matched, 'drawings': kinds}
        evidence['unassessed'] = [kind for kind in evidence['unassessed'] if kind not in kinds]
    return {'type': 'FeatureCollection', 'evidence': evidence, 'features': features}


def save_map(document, scene, image_path, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image

    get_px = image_projection(scene)
    colors = {'building': '#ffbd53', 'tree': '#65e6db', 'vegetation': '#beec7b',
              'fence_line': '#fd98da', 'garden_bed': '#e9b1ff', 'tree_trunk_location': '#fff37e'}
    observed = [(f['properties'], transform(get_px, shape(f['geometry']))) for f in document['features']]
    parcels = [g for p, g in observed if p['role'] == 'candidate_parcel']
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.9), facecolor='white')
    extent = box(0, 0, scene['image_width'], scene['image_height'])
    if parcels:
        visible = unary_union(parcels).intersection(extent)
        if not visible.is_empty:
            w, s, e, n = visible.bounds
            size = max(e-w, n-s) * 1.22
            cx, cy = (w+e)/2, (s+n)/2
            extent = box(cx-size/2, cy-size/2, cx+size/2, cy+size/2)
    w, s, e, n = extent.bounds
    with Image.open(image_path) as image:
        for ax in axes:
            ax.imshow(image)
            ax.set(xlim=(w, e), ylim=(n, s), aspect='equal')
            ax.set_axis_off()
    for props, geo in observed:
        if props['role'] == 'address_point':
            for ax in axes:
                ax.scatter(geo.x, geo.y, marker='X', s=55, color='#ff73b2', edgecolor='black', linewidth=.8, zorder=5)
            continue
        parcel = props['role'] == 'candidate_parcel'
        kind = props.get('kind')
        if not parcel and kind not in colors:
            continue
        if geo.geom_type == 'LineString':
            axes[1].plot(*geo.xy, color=colors[kind], lw=2.2, zorder=5)
            continue
        if geo.geom_type == 'Point':
            axes[1].scatter(geo.x, geo.y, color=colors[kind], s=22, edgecolor='black', zorder=5)
            continue
        for poly in getattr(geo, 'geoms', [geo]):
            for ring in (poly.exterior, *poly.interiors):
                for ax in (axes if parcel else [axes[1]]):
                    ax.plot(*ring.xy, color='white' if parcel else colors[kind], linewidth=2 if parcel else 1.4,
                            linestyle='--' if parcel else '-', zorder=4 if parcel else 3)
    a = document['evidence']
    number = a['subject_address'].split(',')[0].title()
    fig.suptitle(number, x=.035, ha='left', fontsize=19, fontweight='bold')
    axes[0].set_title('Address point and mapped parcel', loc='left', fontsize=11)
    axes[1].set_title('Roof, canopy and vegetation outlines', loc='left', fontsize=11)
    styles = [('Mapped parcel', '#525963', '--'), ('Building', '#bc7414', '-'), ('Tree crown', '#148a84', '-'), ('Vegetation', '#6e8e2e', '-')]
    handles = [Line2D([], [], color=c, linestyle=style, lw=2, label=label) for label, c, style in styles]
    handles.insert(0, Line2D([], [], color='#ce4084', marker='X', linestyle='none', label='Address point'))
    ground_kinds = {p['kind'] for p, _ in observed if p['role'] == 'fieldwork_drawing'}
    for kind in sorted(ground_kinds):
        handles.append(Line2D([], [], color=colors[kind], marker='o' if kind == 'tree_trunk_location' else None,
                              lw=2, label=kind.replace('_', ' ').capitalize()))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .045), ncols=5, frameon=False)
    caption = ('Ground-feature drawings retain their Fieldwork item and revision.' if ground_kinds else
               'Outlines show image observations. Garden beds, fence lines and trunk positions await separate review.')
    fig.text(.5, .027, caption,
             ha='center', fontsize=9, color='#46505a')
    source = (a.get('parcel_dataset') or {}).get('attribution') or 'Vicmap Parcel'
    imagery = a.get('imagery_provider') or 'archived address capture'
    fig.text(.5, .002, f'Imagery · {imagery.capitalize()}    |    Parcels · {source}', ha='center', fontsize=8, color='#545d64')
    fig.subplots_adjust(left=.03, right=.97, bottom=.13, top=.86, wspace=.04)
    fig.savefig(output, dpi=160, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--case', nargs=2, action='append', required=True, metavar=('SCENE', 'ADDRESS_ID'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--map', action='store_true', help='also draw each case over its verified original image')
    parser.add_argument('--fieldwork-export', type=Path, help='include registered garden bed, fence line and tree trunk drawings from a native Fieldwork image-project export')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fieldwork = json.loads(args.fieldwork_export.read_bytes()) if args.fieldwork_export else None
    for scene_id, address in args.case:
        folder = args.root/'data/scenes'/validate_id(scene_id)
        scene = json.loads((folder/'latest.json').read_bytes())
        parcels, digest, source = lots.parcels_for_scene(scene, args.root, offline=True)
        address_id = int(address)
        if not lots.address_row(args.root, address_id):
            raise ValueError(f'Unknown address {address_id}')
        seed = lots.address_seed({**scene, 'address_id': address_id}, args.root)
        review_file = folder/'review.json'
        review = json.loads(review_file.read_bytes()) if review_file.exists() else {}
        current = bool(review) and review.get('model_signature') == scene['model_signature']
        objects = review['objects'] if current else scene['objects']
        doc = inventory(scene, objects, parcels, seed, layer='edited' if current else 'model',
                        revision=review.get('revision') if current else None, fieldwork=fieldwork)
        doc['evidence'].update(parcel_source=source, parcels_sha256=digest, older_review_ignored=bool(review) and not current)
        name = f'{address_id}-{scene_id}'
        (args.out/f'{name}.geojson').write_text(json.dumps(doc, indent=1) + '\n')
        if args.map:
            image_path = folder/(scene['image_sha256']+'.png')
            with image_path.open('rb') as image_file:
                if hashlib.file_digest(image_file, 'sha256').hexdigest() != scene['image_sha256']:
                    raise ValueError('Image content does not match the scene')
            save_map(doc, scene, image_path, args.out/f'{name}.png')
        print(name, doc['evidence']['lookup']['method'], json.dumps(doc['evidence']['counts'], sort_keys=True))


if __name__ == '__main__':
    main()
