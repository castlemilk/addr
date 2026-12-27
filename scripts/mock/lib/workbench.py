"""The made-up district as the workbench's scenes see it: what stands on each lot, an aerial of any part of it drawn as
flat shapes, and the outlines a detector would report there. Homes come from world.mjs. Past its last street the same
grid goes on with invented houses that have no address, so a scan of the whole district has something to find."""
import hashlib
import io
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon, box

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from scripts.ml.scene_extract import HEIGHTS, group_objects, save_scene
from scripts.ml.scene_split import image_split_audit
from scripts.ml.tiles import WORLD_SPAN_M, lonlat_to_tile_xy, tile_xy_to_lonlat

CENTRE = (145.3125, -37.7904)
EAST, NORTH = 111320*math.cos(math.radians(CENTRE[1])), 110990
RUN = '50011498c0de0014'
sha = lambda text: hashlib.sha256(text if isinstance(text, bytes) else text.encode()).hexdigest()
short = lambda text: sha('addr mock '+text)[:16]
dice = lambda seed: random.Random('addr mock '+seed)
WORLD = json.loads((ROOT/'data/mock/workbench.json').read_text())
HOMES = WORLD['homes']


def days_ago(days, hours=0):
    return WORLD['today']/1000-days*86400+hours*3600


def iso(days, hours=0):
    return time.strftime('%Y-%m-%dT%H:%M:%S.000Z', time.gmtime(days_ago(days, hours)))


def lonlat(x, y):
    return CENTRE[0]+x/EAST, CENTRE[1]+y/NORTH


def metres(lon, lat):
    return (lon-CENTRE[0])*EAST, (lat-CENTRE[1])*NORTH


def rect(x, y, w, h):
    return [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]


# --- Roofs ------------------------------------------------------------------------------------------------------------

def roof(x, y, w, h, form, eave, rise):
    """Faces as (ring, heights), for a rectangle whose ridge runs along its long side."""
    if form == 'flat':
        return [(rect(x, y, w, h), [eave]*4)]
    turned = w > h
    if turned:
        x, y, w, h = y, x, h, w
    m, top, e = x+w/2, eave+rise, eave
    if form == 'gable':
        faces = [([(x, y), (m, y), (m, y+h), (x, y+h)], [e, top, top, e]), ([(m, y), (x+w, y), (x+w, y+h), (m, y+h)], [top, e, e, top])]
    else:
        a, b = (m, y+w/2), (m, y+h-w/2)
        faces = [([(x, y), (x+w, y), a], [e, e, top]), ([(x+w, y), (x+w, y+h), b, a], [e, e, top, top]),
                 ([(x+w, y+h), (x, y+h), b], [e, e, top]), ([(x, y+h), (x, y), a, b], [e, e, top, top])]
    return [([(q, p) for p, q in ring][::-1], z[::-1]) for ring, z in faces] if turned else faces


FAMILY = {'flat': 'flat', 'gable': 'gabled', 'hip': 'hipped'}
COLOURS = ('#9c5b48', '#8d8f96', '#6f7378', '#a9785a', '#b3aca0', '#5e6a72', '#8a4f45')


def building(key, x, y, w, h, form, *, label='Building roof', eave=2.7, pitch=22, colour=None, **more):
    rise = 0 if form == 'flat' else min(w, h)/2*math.tan(math.radians(pitch))
    return {'kind': 'building', 'key': key, 'label': label, 'ring': rect(x, y, w, h), 'form': form, 'height': eave,
            'faces': roof(x, y, w, h, form, eave, rise), 'colour': colour or COLOURS[int(sha(key)[:4], 16) % len(COLOURS)], **more}


def shape(kind, key, ring, colour, label=None, **more):
    return {'kind': kind, 'key': key, 'ring': ring, 'colour': colour, 'label': label or kind.replace('_', ' ').capitalize(), **more}


def crown(roll, x, y, radius, points=13):
    return [(x+radius*(.86+.2*roll.random())*math.cos(t*2*math.pi/points), y+radius*(.86+.2*roll.random())*math.sin(t*2*math.pi/points)) for t in range(points)]


# --- What stands where ------------------------------------------------------------------------------------------------

KNOWN = {}
for home in HOMES:
    KNOWN.setdefault((home['row'], home['side'], home['n']), home)
FORMS = {'gable': 'gable', 'hip': 'hip', 'hip-and-valley': 'hip', 'dutch-gable': 'hip', 'flat': 'flat', 'skillion': 'flat', 'unknown': 'hip'}


def on_lot(row, side, n):
    """Everything on one 18 by 36 metre lot."""
    key, x, y = f'{row}/{side}/{n}', -108+n*18, (row-4)*92+(46 if side else 0)
    roll, out, home = dice('lot '+key), [], KNOWN.get((row, side, n))
    if home:
        house, shed, trees = home['house'], home['shed'], home['trees']
        solar, pool, address = home['solar'], home['pool'], home['id']
        form, eave, pitch = (FORMS[house['roof']], max(2.4, house['height']-1.9), house['pitch']) if house else ('flat', 2.4, 0)
    else:
        what = roll.random()
        house = None if what < .07 else {'x': x+3, 'y': y+(7 if side else 11), 'w': roll.uniform(10.5, 12), 'h': roll.uniform(14, 18)}
        shed = {'x': x+13, 'y': y+30 if side else y+2, 'w': 3.4, 'h': 3} if roll.random() < .45 else None
        trees = [{'x': x+roll.uniform(2, 16), 'y': y+(36-roll.uniform(1.5, 9) if side else roll.uniform(1.5, 9)), 'radius': roll.uniform(1.2, 4.2), 'height': roll.uniform(3, 14)} for _ in range(roll.randint(0, 4))]
        solar, pool, address = (roll.randint(6, 24) if roll.random() < .3 else 0), roll.random() < .12, None
        form, eave, pitch = roll.choice(('gable', 'hip', 'hip', 'flat')), roll.choice((2.7, 2.7, 5.4)), roll.randint(15, 28)
    first = address == 29790
    front, back = (y+36, y) if side else (y, y+36)
    if house:
        bx, by, bw, bh = house['x'], house['y'], house['w'], house['h']
        near = by+bh if side else by
        out.append(shape('driveway', 'drive '+key, rect(x+.5, min(front, near), 2.8, abs(near-front)), '#a5a29c', label='Driveway'))
        if roll.random() < .6 or first:
            out.append(shape('car', 'car '+key, rect(x+1, (near+1.2 if side else near-5.7), 1.8, 4.5), roll.choice(('#d8dade', '#31435c', '#8c2f32', '#22262b')), label='Vehicle, driveway', height=1.5))
        if pool or first:
            out.append(shape('pool', 'pool '+key, rect(x+3.5, y+1.6 if side else back-5, 7.5, 3.6), '#4fb6cc', label='Pool'))
        out.append(building('house '+key, bx, by, bw, bh, form, eave=eave, pitch=pitch, address=address, label='Building roof'))
        roofed = 'house '+key
        if solar or first:
            across = min(6, max(2, solar//3))
            out.append(shape('solar_panel', 'solar '+key, rect(bx+bw*.58, by+bh*.36, min(bw*.34, .75*across), 3.3), '#26344f', label='Solar array', parent=roofed, height=.15, base=eave))
        if first or roll.random() < .2:
            out.append(shape('skylight', 'skylight '+key, rect(bx+bw*.22, by+bh*.3, 1.1, 1.1), '#dfeaf0', label='Skylight', parent=roofed, height=.1, base=eave))
        if first or roll.random() < .15:
            out.append(shape('chimney', 'chimney '+key, rect(bx+bw*.3, by+bh*.66, .9, .9), '#5b4038', label='Chimney', parent=roofed, height=1.1, base=eave))
    elif not home or home['kind'] == 'empty':
        out.append(shape('vegetation', 'grass '+key, rect(x+1, y+1, 16, 34), '#93a35f', label='Long grass'))
    if shed:
        out.append(building('shed '+key, shed['x'], shed['y'], shed['w'], shed['h'], 'flat', label='Shed', eave=2.3, structure_kind='shed'))
    if roll.random() < .3:
        out.append(shape('vegetation', 'hedge '+key, rect(x+5, front-1.4 if side else front+.3, 8, 1.1), '#55733f', label='Hedge', height=1.4))
    if first or roll.random() < .08:
        cx, cy = x+14.5, y+3.5 if side else back-3.5
        out.append(shape('other', 'trampoline '+key, crown(dice('t'+key), cx, cy, 1.6, 12), '#30343a', label='Trampoline', height=.9))
    for i, t in enumerate(trees):
        out.append(shape('tree', f'tree {key} {i}', crown(dice(f'crown {key} {i}'), t['x'], t['y'], t['radius']), roll.choice(('#476a3b', '#3f6136', '#587a45')), label='Tree canopy', height=t['height']))
    return out


def on_street(row, n):
    """The street below row's first lots and the reserve behind them, one 18 metre length at a time."""
    x, y, key, roll = -108+n*18, (row-4)*92, f'{row}/{n}', dice(f'street {row}/{n}')
    out = [shape('road', 'road '+key, rect(x, y-8, 18, 6), '#77777a', label='Road'),
           shape('footpath', 'path '+key, rect(x, y-1.5, 18, 1.2), '#b9b5ac', label='Footpath')]
    if roll.random() < .35:
        out.append(shape('car', 'parked '+key, rect(x+roll.uniform(2, 11), y-4.2, 4.6, 1.8), roll.choice(('#e6e6e3', '#445a4a', '#a33d2c')), label='Vehicle, street', height=1.5))
    if row % 3 == 0:
        wave = [(x+i*3, y+41+math.sin((x+i*3)/9)*1.2) for i in range(7)]
        out.append(shape('water', 'creek '+key, [(a, b-1.6) for a, b in wave]+[(a, b+1.6) for a, b in wave[::-1]], '#5b8794', label='Creek'))
    return out


#: Buildings a street of houses doesn't have, each in a tile of its own. The keys are the ids that addr's browser checks open.
SPECIAL = {}


def special(tile, dx, dy, make):
    west, north = tile_xy_to_lonlat(tile[0], tile[1], 17)
    x, y = metres(west, north)
    for item in make(x+dx, y-dy):
        SPECIAL.setdefault(tile, []).append(item)


def units(x, y):
    """One building made of six joined roofs."""
    made = [building(f'units {x:.0f} {i}', x+i*8, y, 8, 13, 'gable', label=f'Attached unit {i+1} of 6', eave=5.4, group='units') for i in range(6)]
    return made


def depot(x, y):
    made = [building('depot', x, y, 62, 34, 'flat', label='Warehouse and trade counter with loading docks along its southern wall, roof levels not separated', eave=7.5, commercial=True)]
    made += [building(f'container {i}', x+4+i*2.6, y-11, 2.44, 6.1, 'flat', label='Shipping container', eave=2.6, structure_kind='shipping-container', colour=('#2f5d8a', '#8a3b2f', '#3c7a4b')[i % 3]) for i in range(5)]
    made += [building('tank', x+40, y-9, 3, 3, 'flat', label='Water tank', eave=2.2, structure_kind='water-tank'), building('sail', x+48, y-12, 7, 7, 'flat', label='Fabric shade sail', eave=2.8, structure_kind='shade-sail', colour='#c9b48a')]
    return made


special((118440, 80408), 40, 60, depot)
special((118443, 80413), 60, 70, units)


def features(west, south, east, north):
    """All shapes that touch a box in metres, from the ground up."""
    found = []
    for items in SPECIAL.values():
        found += [i for i in items if touches(i['ring'], west, south, east, north)]
    blocked = [Polygon(i['ring']).buffer(3) for i in found]
    for row in range(math.floor((south-92)/92)+4, math.ceil((north+92)/92)+5):
        for n in range(math.floor((west+108)/18)-1, math.ceil((east+108)/18)+1):
            near = on_street(row, n)+on_lot(row, 0, n)+on_lot(row, 1, n)
            found += [i for i in near if touches(i['ring'], west, south, east, north) and not (i['kind'] not in ('road', 'footpath') and any(b.intersects(Polygon(i['ring'])) for b in blocked))]
    order = {'water': 0, 'road': 0, 'footpath': 1, 'driveway': 1, 'vegetation': 1, 'pool': 2, 'building': 3, 'other': 3, 'solar_panel': 4, 'skylight': 4, 'chimney': 4, 'car': 5, 'tree': 6}
    return sorted(found, key=lambda i: order[i['kind']])


def touches(ring, west, south, east, north):
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    return max(xs) > west and min(xs) < east and max(ys) > south and min(ys) < north


# --- The picture ------------------------------------------------------------------------------------------------------

class Frame:
    """A north-up square of the district, with the affines a scene stores."""

    def __init__(self, x, y, pixels, mpp):
        self.x, self.y, self.pixels, self.mpp = x, y, pixels, mpp
        self.lon, self.lat = lonlat(x, y)
        self.scale = WORLD_SPAN_M*math.cos(math.radians(self.lat))
        self.origin = lonlat_to_tile_xy(self.lon, self.lat, 0)
        self.half = pixels/2
        self.to_metres = [[mpp, 0], [0, -mpp], [-self.half*mpp, self.half*mpp]]
        self.to_pixels = [[1/mpp, 0], [0, -1/mpp], [self.half, self.half]]
        # The district is laid out on plain degrees and a scene on web-map metres. They differ by a third of a percent northwards.
        self.kx, self.ky = self._local(x+100, y)[0]/100, self._local(x, y+100)[1]/100
        reach = pixels*mpp/2+6
        self.box = (x-reach, y-reach, x+reach, y+reach)

    def _local(self, x, y):
        tx, ty = lonlat_to_tile_xy(*lonlat(x, y), 0)
        return (tx-self.origin[0])*self.scale, (self.origin[1]-ty)*self.scale

    def local(self, p):
        return (p[0]-self.x)*self.kx, (p[1]-self.y)*self.ky

    def pixel(self, p):
        x, y = self.local(p)
        return x/self.mpp+self.half, self.half-y/self.mpp

    def bounds(self):
        corners = [tile_xy_to_lonlat(self.origin[0]+sx*self.half*self.mpp/self.scale, self.origin[1]-sy*self.half*self.mpp/self.scale, 0) for sx, sy in ((-1, -1), (1, 1))]
        return [corners[0][0], corners[0][1], corners[1][0], corners[1][1]]


def shade(colour, by):
    rgb = [int(colour[i:i+2], 16) for i in (1, 3, 5)]
    return tuple(max(0, min(255, round(v*by))) for v in rgb)


FONT = ImageFont.load_default(size=22)


def aerial(frame, items, *, light=1., dry=0., hide=(), shift=(0, 0), smooth=2):
    """Flat shapes with a little shade on each roof face. `light`, `dry` and `shift` stand for another day's photograph."""
    s = smooth
    size = frame.pixels*s
    grass = (round(124+34*dry), round(143+6*dry), round(102-4*dry))
    image = Image.new('RGB', (size, size), shade('#{:02x}{:02x}{:02x}'.format(*grass), light))
    draw = ImageDraw.Draw(image)

    def on(ring, dx=0., dy=0.):
        return [((q[0]+shift[0])*s, (q[1]+shift[1])*s) for q in (frame.pixel((p[0]+dx, p[1]+dy)) for p in ring)]
    west, south, east, north = frame.box
    for row in range(math.floor(south/92)+3, math.ceil(north/92)+6):  # Fences, and a lighter lawn on every second lot.
        for side in (0, 1):
            y = (row-4)*92+46*side
            for n in range(math.floor((west+108)/18)-1, math.ceil((east+108)/18)+1):
                ring = on(rect(-108+n*18, y, 18, 36))
                draw.polygon(ring, fill=shade('#{:02x}{:02x}{:02x}'.format(*grass), light*(1.05 if (n+row+side) % 2 else .97)))
                draw.line(ring+ring[:1], fill=shade('#8b8168', light), width=s)
    for item in items:
        if item['key'] in hide:
            continue
        if item['kind'] == 'building':
            draw.polygon(on(item['ring'], .7, -.7), fill=shade('#{:02x}{:02x}{:02x}'.format(*grass), light*.55))
            for ring, z in item['faces']:
                run = np.array(ring)
                a = np.c_[run, np.ones(len(run))]
                slope = np.linalg.lstsq(a, np.array(z), rcond=None)[0]
                draw.polygon(on(ring), fill=shade(item['colour'], light*(1.02-slope[0]*.42+slope[1]*.3)))
            if len(item['faces']) == 1:
                draw.line(on(item['ring'])+on(item['ring'][:1]), fill=shade(item['colour'], light*1.15), width=s)
            continue
        if item['kind'] == 'tree':
            draw.polygon(on(item['ring'], .8, -.8), fill=shade('#{:02x}{:02x}{:02x}'.format(*grass), light*.6))
        draw.polygon(on(item['ring']), fill=shade(item['colour'], light))
        if item['kind'] == 'solar_panel':
            (x0, y0), (x1, y1) = item['ring'][0], item['ring'][2]
            for i in range(1, 6):
                draw.line(on([(x0+(x1-x0)*i/6, y0), (x0+(x1-x0)*i/6, y1)]), fill=shade('#8195b5', light), width=s//2 or 1)
        if item['kind'] == 'tree':
            cx, cy = np.mean(item['ring'], axis=0)
            draw.polygon(on([(cx+(p[0]-cx)*.55-.2, cy+(p[1]-cy)*.55+.2) for p in item['ring']]), fill=shade(item['colour'], light*1.16))
    if s > 1:
        image = image.resize((frame.pixels, frame.pixels), Image.Resampling.BOX)
    ImageDraw.Draw(image).text((8, frame.pixels-30), 'MOCK', fill=(255, 255, 255), font=FONT)
    return image


def png(image):
    out = io.BytesIO()
    image.save(out, format='PNG', compress_level=6)
    return out.getvalue()


# --- The outlines -----------------------------------------------------------------------------------------------------

def surface(item, frame):
    """The editable roof: faces clipped by the photograph, with the folds between them."""
    edge = box(-frame.half*frame.mpp, -frame.half*frame.mpp, frame.half*frame.mpp, frame.half*frame.mpp)
    vertices, faces, parts, ends = [], [], [], {}

    def at(p, z):
        for i, v in enumerate(vertices):
            if abs(v[0]-p[0]) < 1e-4 and abs(v[1]-p[1]) < 1e-4:
                return i
        vertices.append([round(p[0], 9), round(p[1], 9), round(z, 6)])
        return len(vertices)-1
    for ring, z in item['faces']:
        local = [frame.local(p) for p in ring]
        plane = np.linalg.lstsq(np.c_[local, np.ones(len(local))], np.array(z), rcond=None)[0]
        cut = Polygon(local).intersection(edge)
        if cut.geom_type != 'Polygon' or cut.area < .05:
            continue
        points = list(cut.exterior.coords)[:-1] if Polygon(cut.exterior).exterior.is_ccw else list(cut.exterior.coords)[:0:-1]
        face = [at(p, float(plane @ [p[0], p[1], 1])) for p in points]
        faces.append(face)
        parts.append({'ring_meters': [vertices[i][:2] for i in face], 'ring_z': [vertices[i][2] for i in face]})
        for a, b in zip(face, face[1:]+face[:1]):
            ends[tuple(sorted((a, b)))] = ends.get(tuple(sorted((a, b))), 0)+1
    edges = [{'a': a, 'b': b, 'kind': 'ridge' if abs(vertices[a][2]-vertices[b][2]) < .05 else 'hip'} for (a, b), n in ends.items() if n > 1]
    if not faces:
        return {}
    family = FAMILY[item['form']]
    lines = [{'line_meters': [vertices[e['a']][:2], vertices[e['b']][:2]], 'kind': e['kind']} for e in edges]
    return {'roof_annotation': {'schema_version': 1, 'roof_type': family, 'vertices': vertices, 'faces': faces, 'edges': edges}, 'roof_parts': parts, 'roof_lines': lines,
            'roof_type': family, 'roof_geometry_source': 'image-guided-prior', 'roof_geometry_note': 'Mock roof. Its shape and heights are made up.'}


def measure(ring, affine, item):
    """The size of an outline as addr's extraction records it. The colour is the one it was drawn in."""
    metric = Polygon(np.c_[ring, np.ones(len(ring))] @ affine)
    corners = np.array(metric.minimum_rotated_rectangle.exterior.coords)
    sides = np.diff(corners, axis=0)
    lengths = np.hypot(*sides.T)[:2]
    way = sides[int(np.argmax(lengths))]
    return {'height_m': float(HEIGHTS.get(item['kind'], 1.)), 'base_m': 0., 'height_source': 'class-prior', 'height_verified': False, 'width_m': round(float(min(lengths)), 2),
            'length_m': round(float(max(lengths)), 2), 'area_m2': round(metric.area, 2), 'rotation_deg': round(float(np.degrees(np.arctan2(way[1], way[0]))) % 180, 1),
            'color': item['colour'], 'footprint_area_px': round(Polygon(ring).area, 2)}


PROMPT = {'building': 'building roof', 'tree': 'tree canopy', 'solar_panel': 'solar panel', 'pool': 'swimming pool', 'footpath': 'sidewalk', 'vegetation': 'grass'}


def objects(scene_id, frame, items, *, ids=None, kinds=None, jitter=.0, score=None):
    """What the detector would have said about the shapes in view, each with an id that stays the same between runs."""
    ids, out, named = ids or {}, [], {}
    edge = box(0, 0, frame.pixels, frame.pixels)
    affine = np.array(frame.to_metres)
    for item in items:
        if kinds and item['kind'] not in kinds:
            continue
        roll = dice(f'{scene_id} {item["key"]}')
        ring = [frame.pixel(p) for p in item['ring']]
        if jitter:
            ring = [(x+roll.uniform(-jitter, jitter), y+roll.uniform(-jitter, jitter)) for x, y in ring]
        cut = Polygon(ring).intersection(edge)
        if cut.geom_type != 'Polygon' or cut.area < max(12, .12*Polygon(ring).area):
            continue
        ring = [[round(float(x), 9), round(float(y), 9)] for x, y in list(cut.exterior.coords)[:-1]]
        oid = ids.get(item['key']) or short(scene_id+' '+item['key'])
        named[item['key']] = oid
        model = measure(ring, affine, item)
        model.update({k: float(round(item[f], 2)) for k, f in (('height_m', 'height'), ('base_m', 'base')) if item.get(f) is not None})
        obj = {'id': oid, 'kind': item['kind'], 'label': item['label'], 'ring': ring, 'status': 'candidate', 'geometry_reviewed': False,
               'source': 'sam3-text-onnx', 'score': round((score or {}).get(item['key'], min(.98, roll.gauss(.84, .09))), 4), 'prompt': PROMPT.get(item['kind'], item['kind']), 'model': model}
        if item['kind'] == 'solar_panel':
            model.update(placement='roof', solar={'tilt_deg': 22, 'azimuth_deg': 0, 'clearance_m': .1})
        if item.get('parent') in named:
            obj['parent_id'] = named[item['parent']]
        if item.get('address'):
            obj['address_id'] = item['address']
        if item.get('group'):
            obj['group_id'] = item['group']
        if item.get('structure_kind'):
            obj['structure_kind'] = item['structure_kind']
        if item['kind'] == 'vegetation':
            obj['vegetation_type'] = 'hedge' if item['label'] == 'Hedge' else 'grass'
        if item['kind'] == 'building' and item.get('structure_kind') != 'shade-sail':
            obj.update(surface(item, frame))
        out.append(obj)
    return out, named


def region(frame, provider='google', zoom=20):
    x, y = lonlat_to_tile_xy(frame.lon, frame.lat, 17)
    group = f'z17:{math.floor(x)}:{math.floor(y)}'
    bounds = frame.bounds()
    return {'provider': provider, 'requested_bounds': bounds, 'bounds': bounds, 'imagery_zoom': zoom, 'span_m': round(frame.pixels*frame.mpp, 3), 'native_meters_per_pixel': frame.mpp,
            'spatial_group': group, 'split': 'unassigned'}


CLEARED = set()


def clear(scene_id):
    """A new seed starts each scene again: a review kept from the last one would belong to other outlines."""
    if scene_id not in CLEARED:
        CLEARED.add(scene_id)
        shutil.rmtree(ROOT/'data/scenes'/scene_id, ignore_errors=True)


def scene(scene_id, title, frame, image, found, *, address=None, cohort=None, place=None, **more):
    clear(scene_id)
    joined = {o['id']: o['group_id'] for o in found if o.get('group_id')}
    groups = group_objects(found)
    for obj in found:
        obj['group_id'] = joined.get(obj['id'], obj.get('group_id'))
        if obj['group_id'] is None:
            del obj['group_id']
    used = {o.get('group_id') for o in found}
    groups = [g for g in groups if g['id'] in used]+[{'id': g, 'label': 'Six joined units'} for g in sorted(set(joined.values()))]
    model = {'schema_version': 1, 'id': scene_id, 'address_id': address, 'cohort': cohort, 'title': title, 'centroid': {'lon': frame.lon, 'lat': frame.lat},
             'image_width': frame.pixels, 'image_height': frame.pixels, 'pixel_to_meters': frame.to_metres, 'meters_to_pixel': frame.to_pixels,
             'objects': found, 'groups': groups,
             'scans': {k: {'status': 'complete', 'count': sum(o['kind'] == k for o in found), 'prompt': PROMPT.get(k, k)} for k in ('building', 'tree', 'road', 'car', 'solar_panel', 'pool', 'driveway', 'footpath', 'vegetation', 'water')},
             'height_note': 'Mock heights. Nothing here was measured.', 'analysis': {'pipeline': 'mock-drawing-v1', 'inference_profile': sha('mock inference')}, **more}
    if place:
        splits = image_split_audit(model, 'unassigned')['splits']
        model['region'] = {**place, 'split': splits[0] if len(splits) == 1 else 'unassigned'}
    data = png(image)
    model['image_sha256'] = sha(data)
    return save_scene(model, data, ROOT)


def save_review(scene_id, model, edited, *, revision=1, classes=(), days=2, by='Robin Sample', history=None, groups=None, signature=None):
    folder = ROOT/'data/scenes'/scene_id
    review = {'revision': revision, 'model_signature': signature or model['model_signature'], 'objects': edited, 'groups': model['groups'] if groups is None else groups,
              'reviewed_classes': list(classes), 'updated_at': iso(days, 9), 'updated_by': by, 'history': history or []}
    (folder/'review.json').write_text(json.dumps(review))
    return review


def latest(scene_id):
    return json.loads((ROOT/'data/scenes'/scene_id/'latest.json').read_text())

