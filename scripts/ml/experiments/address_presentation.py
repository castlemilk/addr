"""Render the model-house evidence from scored native images, map outlines and an audited roof."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from ..scene_training import atomic_json, atomic_text
from .address_model import reference_pixels
from .address_pair import compare, source
from .address_surface import surfaces, write_obj

METHODS = {'map_a0_dino': 'Map · DINO', 'map_a1_dino_sam3': 'Map · DINO + SAM3',
           'whole_image': 'Whole-image detector', 'address_window': 'Address crop',
           'rotation_vote': 'Four rotations', 'photo_eaves': 'Image-edge refinement',
           'supported_assembly': 'Attached-roof detection', 'repeated_assembly': 'Garage + rotation check',
           'registered_other': 'Close-up mapped onto wide view', 'paired_eaves': 'Two-view roof average'}


def focus_box(reference, image_size, aspect=1.65):
    """Frame the same area in both panels, even when one detector misses a wing."""
    x0, y0, x1, y1 = Polygon(reference['ring']).bounds
    width = max((x1 - x0) * 1.19, (y1 - y0) * 1.19 * aspect)
    height = width / aspect
    left = float(np.clip((x0 + x1 - width) / 2, 0, max(0, image_size[0] - width)))
    top = float(np.clip((y0 + y1 - height) / 2, 0, max(0, image_size[1] - height)))
    return [left, top, width, height]


def font(size, bold=False):
    fonts = ('Arial Bold.ttf', 'DejaVuSans-Bold.ttf') if bold else ('Arial.ttf', 'DejaVuSans.ttf')
    for family in fonts:
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def comparison_figure(path, case):
    photo = source(case)
    width, height = 573, 347
    left, top, field_w, field_h = focus_box(case['reference'], photo.size, width / height)
    zoom = photo.resize((width, height), Image.Resampling.BICUBIC, box=(left, top, left + field_w, top + field_h))
    page = Image.new('RGB', (1260, 671), '#f6f4ee')
    pen = ImageDraw.Draw(page)
    ink, secondary, green = '#162e2d', '#425654', '#08645c'
    pen.text((42, 26), case['address'].split(',')[1].strip() + '   /   ROOF MODELLING', fill=secondary, font=font(19))
    pen.text((40, 54), case['address'].split(',')[0].title(), fill=ink, font=font(46, True))
    pen.text((42, 121), 'Comparison against the reviewed eaves on the same aerial image', fill=secondary, font=font(23))

    def draw_ring(layer, coords, colour, dashed):
        points = np.array([[(x-left)*width/field_w, (y-top)*height/field_h] for x,y in coords])
        points = np.vstack([points, points[0]])
        if not dashed:
            points = [tuple(p) for p in points]
            layer.line(points, fill='#123b3b', width=6, joint='curve')
            layer.line(points, fill=colour, width=3, joint='curve')
            return
        offset = 0.
        for a, b in zip(points[:-1], points[1:], strict=True):
            length = np.linalg.norm(b-a)
            if length < 1e-8:
                continue
            pos = 0.
            while pos < length:
                phase = (offset + pos) % 13
                on = phase < 7
                end = min(length, pos + (7 if on else 13) - phase + 1e-8)
                if on:
                    seg = [tuple(a + (b-a)*s/length) for s in (pos, end)]
                    layer.line(seg, fill='#3a3027', width=4)
                    layer.line(seg, fill=colour, width=2)
                pos = end
            offset += length

    for x, key in ((42, 'whole_image'), (644, 'repeated_assembly')):
        score = case['scores'][key]
        pen.text((x, 181), METHODS[key], fill=ink, font=font(23, True))
        pen.text((x+width, 177), f"{score['iou']:.1%}", fill=green, font=font(29, True), anchor='rt')
        panel = zoom.copy()
        brush = ImageDraw.Draw(panel)
        for obj, colour, dashed in ((case['predictions'][key], '#79ffe5', False), (case['reference'], '#ffda70', True)):
            if obj:
                for ring in [obj['ring'], *obj.get('holes', [])]:
                    draw_ring(brush, ring, colour, dashed)
        page.paste(panel, (x, 218))
        pen.text((x, 583), f"{score['omitted_m2']:.1f} m² missed    ·    {score['mean_boundary_m']:.2f} m mean edge error",
                 fill=ink, font=font(20))
    pen.line((42, 631, 82, 631), fill='#128375', width=4)
    pen.text((92, 620), 'Detected roof', fill=secondary, font=font(19))
    for x in (257, 270, 283):
        pen.line((x, 631, x+7, 631), fill='#ab7a10', width=3)
    pen.text((300, 620), 'Reviewed eaves', fill=secondary, font=font(19))
    pen.text((1217, 620), 'Percentages show area overlap (IoU)', fill=secondary, font=font(19), anchor='rt')
    page.save(path)


def browser_case(row):
    image = source(row)
    lot = reference_pixels(row['parcel']['geometry'], row['frame'])
    return {**{k: row[k] for k in ('address', 'scene_id', 'reference', 'predictions', 'scores', 'objects')},
            'size': image.size, 'focus': focus_box(row['reference'], image.size),
            'lot': {'ring': list(lot.exterior.coords), 'holes': [list(h.coords) for h in lot.interiors]},
            'image': 'data:image/png;base64,' + base64.b64encode(Path(row['source_path']).read_bytes()).decode('ascii')}


def house_map(path, all_features, wide, close, pair):
    features = [f for f in all_features if f['properties']['address_id'] == wide['address_id']]
    ids = {}
    for kind in ('solar', 'trees'):
        for m in pair.get('object_agreement', {}).get(kind, {}).get('matches', []):
            ids[(wide['case_id'], m['primary'])] = m['iou']
            ids[(close['case_id'], m['other'])] = m['iou']
    for f in features:
        props = f['properties']
        key = (props['case'], props.get('id'))
        if key in ids:
            props['cross_view_iou'] = ids[key]
    for f in pair.get('features', []):
        method = f['properties']['method']
        if method in ('registered_other', 'paired_eaves'):
            features.append({**f, 'properties': {**f['properties'], 'kind': 'building', 'address_id': wide['address_id'],
                             'wide_scene': wide['scene_id'], 'close_scene': close['scene_id'], 'input_method': pair['input_method'],
                             'decision': pair['status'] if method == 'paired_eaves' else 'registered_close_outline'}})
    features.append({'type': 'Feature', 'geometry': wide['parcel']['geometry'],
                     'properties': {'kind': 'parcel', 'address_id': wide['address_id'], 'lots': wide['parcel']['lots'],
                                    'source': wide['parcel']['source']}})
    atomic_json(path, {'type': 'FeatureCollection', 'features': features})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', type=Path, required=True)
    parser.add_argument('--wide', required=True)
    parser.add_argument('--close', required=True)
    parser.add_argument('--database', type=Path, default=Path('data/australia_geo.db'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scores = json.loads((args.compare/'results.json').read_text())['cases']
    rows = {r['scene_id']: json.loads((args.compare/(r['case_id'] + '.json')).read_text()) for r in scores}
    wide, close = rows[args.wide], rows[args.close]
    data = {'close': browser_case(close), 'wide': browser_case(wide), 'methods': METHODS}
    for name, method in (('paired', 'whole_image'), ('assembled-pair', 'supported_assembly'), ('rotated-pair', 'repeated_assembly')):
        pair = compare(wide, close, method)
        atomic_json(args.compare / (name + '.json'), pair)
    if 'predictions' in pair:
        for method in ('registered_other', 'paired_eaves'):
            data['wide']['predictions'][method] = pair['predictions'][method]
            data['wide']['scores'][method] = pair['scores'][method]
        data['wide']['pair_status'] = pair['status']
    data['agreement'] = pair.get('object_agreement')
    house_map(args.out / 'model-house.geojson', json.loads((args.compare/'map.geojson').read_text())['features'], wide, close, pair)
    roofs = surfaces(wide, close, pair, args.database)
    mesh = roofs['models'][roofs['export_model']]['mesh']
    atomic_json(args.out / 'surface.json', roofs)
    write_obj(args.out / 'model-house.obj', mesh, roofs['origin'])
    data['mesh'], data['settings'] = mesh, roofs['settings']
    data['paired_surface'] = roofs['footprint_scene'] == close['scene_id']
    data['controls'] = [r for r in scores if r['address_id'] != close['address_id']]
    comparison_figure(args.out / 'roof-comparison.png', close)
    template = Path(__file__).with_name('address_viewer.html').read_text()
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    atomic_text(args.out / 'model-house.html', template.replace('__ADDRESS_DATA__', payload))
    print(f"{close['address']} | {len(scores)} cases | {mesh['triangle_count']} closed-mesh triangles")


if __name__ == '__main__':
    main()
