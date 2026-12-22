"""Prepare unlabeled features and separate, native-pixel instance overlays."""

import pickle

import cv2
import numpy as np
import torch
from shapely import Polygon
from shapely.affinity import translate

from .. import eave_context as geom
from . import embed_eave_context as emb
from .data_level_contours import dump
from .offer_run_offsets import safety
from .reserve_eave_context import BANKS, INPUT, WORK, files, read, seal, verify

CACHE = WORK / "options.pkl"
MANIFEST = WORK / "offers.json"


def others(rows, r):
    return [translate(Polygon(*rows[j]["start"]), dx, dy) for j, dx, dy in r["peers"]]


def options(k, banks):
    # All that crosses the archive boundary is a shape and how it was generated.
    for bank in banks:
        for o in bank.get(k, []):
            yield o["kind"], Polygon(*o["shape"])


def layer_vectors(sc, fields, p, g, shift):
    """Instance layers for inspection only. Do not flatten the proposals into the parcel."""
    q = translate(p, *(shift / g))
    obs = []
    for j in (0, 1):
        for a, score in zip(sc.cache["p" + str(j)], sc.cache["s" + str(j)], strict=True):
            if score < (0.33 if j == 0 else 0.25):
                continue
            cs = cv2.findContours(
                (a > 127).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            if not cs:
                continue
            c = max(cs, key=cv2.contourArea)
            if cv2.contourArea(c) * g * g < 2:
                continue
            b = Polygon(c[:, 0]).buffer(0).simplify(0.17 / g)
            if b.geom_type != "Polygon" or b.is_empty or b.distance(q) * g > 1.6:
                continue
            ratio = (q & b).area / b.area
            if ratio < 0.10 and b.area > q.area * 1.25:
                continue
            obs.append((b, j, float(score), ratio))
    if not obs:
        return []
    pool = [o for o in obs if o[1] == 0 and o[3] > 0.21]
    if not pool:
        return []
    focus = max(pool, key=lambda o: (q & o[0]).area / (q | o[0]).area * o[2])[0]
    # Split nested evidence only if a second region is independently supported.
    detail = []
    for b, j, confidence, ratio in obs:
        if (b & focus).area > 0.55 * b.area and b.area > 0.54 * focus.area:
            continue
        if b.distance(focus) * g > 1.3 or (b - focus).area * g * g < 1.8:
            continue
        detail.append((b, j, confidence, ratio))
    out = []
    occupied = Polygon()
    for b, _j, confidence, ratio in [
        (focus, 0, max(z[2] for z in pool if z[0].equals(focus)), 1),
        *sorted(detail, key=lambda o: -o[2]),
    ]:
        piece = b - occupied
        if piece.geom_type != "Polygon" or piece.area < 0.56 * b.area:
            continue
        m = geom.raster(piece, sc.im.shape[:2])
        if not m.any():
            continue
        cover = max(
            (s for z, h, s, _ in obs if h == 1 and (z & piece).area > 0.65 * piece.area),
            default=0.0,
        )
        additional = {key: round(float(layer[m, 2].mean()), 3) for key, layer in fields.items()}
        if not out:
            role = "target"
            if cover > 0.31 and b.area * g * g < 45:
                role = "small target"
        elif ratio > 0.55:
            role = "second surface"
        elif cover > 0.30:
            role = "possible cover"
        else:
            role = "nearby roof"
        out.append(
            dict(
                role=role,
                area=round(piece.area * g * g, 2),
                shape=dump(piece),
                score=round(confidence, 3),
                patio=round(cover, 3),
                secondary=additional,
            )
        )
        occupied = occupied.union(piece)
    return out


def matrix(v):
    names = list(v)
    x = np.column_stack([v[k] for k in names]).astype("f")
    if not np.isfinite(x).all():
        raise ValueError("Invalid prediction input")
    return names, x


def collect(rows, photos, banks, nets):
    out = {}
    for i, (k, r) in enumerate(rows.items()):
        g = r["g"]
        p = Polygon(*r["start"])
        near = others(rows, r)
        sc = emb.scene(photos[k])
        fields = emb.maps(nets, sc, p)
        view = geom.register(sc, p, g)
        layers = layer_vectors(sc, fields, p, g, view.shift)
        os = []
        shapes = []
        seen = set()
        for kind, q in options(k, banks):
            key = q.wkb
            if key in seen:
                continue
            seen.add(key)
            if not q.is_valid or q.is_empty:
                continue
            os.append(dict(kind=kind, shape=dump(q), block=safety(p, q, g, near)))
            shapes.append(q)
        names, x = matrix(geom.describe(p, shapes, g, view, fields))
        out[k] = dict(names=names, x=x, offers=os, layers=layers, alignment=view.detail)
        if i % 25 == 0:
            print("measured", i, k, len(os))
    return out


def save(path, record):
    raw = pickle.dumps(record, protocol=5)
    if not path.exists():
        path.write_bytes(raw)
    elif raw != path.read_bytes():
        raise ValueError("changed " + path.name)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    verify()
    banks = [pickle.loads(path.read_bytes()) for path in BANKS]
    packet = read(INPUT)
    out = collect(packet["rows"], packet["photos"], banks, emb.load(3))
    save(CACHE, out)
    seal(
        MANIFEST,
        dict(
            files=files(
                __file__,
                CACHE,
                INPUT,
                emb.__file__,
                geom.__file__,
                *[emb.weights(k, 3) for k in emb.HEADS],
            )
        ),
    )
    print(len(out), sum(len(z["offers"]) for z in out.values()))


if __name__ == "__main__":
    main()
