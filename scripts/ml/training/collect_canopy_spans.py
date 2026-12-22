"""Build fixed evidence banks. Do not expose the held map references to prediction."""

import sys
from collections import Counter

import cv2
import numpy as np
from PIL import Image
from shapely import Polygon

from .. import canopy_spans as geom
from .data_level_contours import dump
from .offer_eave_context import others
from .offer_run_offsets import safety
from .reserve_canopy_spans import DEV, INPUT, OUT, REF, SPLIT, WORK, files, old, read, seal, verify


def field(r, empty=False):
    with Image.open(r["photo"]) as f:
        rgb = np.asarray(f.convert("RGB"))
    masks = {f"{s}{j}": np.empty((0,)) for s in ("s", "p") for j in range(3)}
    if not empty:
        with np.load(old.prev.sam(r)) as saved:
            masks = {k: saved[k] for k in masks}
    return geom.fields(rgb, masks)


def jobs(k, dev, roles, packet):
    role = roles[k]
    if role == "check":
        row = packet["rows"][k]
        p = Polygon(*row["start"])
        yield "local", p, None, row["alignment"]["shiftM"], None
        return
    rec = dev[k]
    p = Polygon(*rec["full"])
    g = rec["g"]
    for key, base in [("intact", p), ("body", Polygon(*rec["primary"]))]:
        if key == "body" and (base ^ p).area * g * g < 1:
            continue
        yield key, base, base, [0, 0], None
        blind = geom.shadow_return(base, g)
        if blind is not None:
            yield key + "-setback", base, base, [0, 0], blind
    for i in range(4):
        case = geom.sever(p, g, 9140 + i)
        if case:
            q, blind = case
            yield "obscured" + str(i), q, p, [0, 0], blind
            if i in (1, 3):
                yield "clear" + str(i), q, p, [0, 0], None
    for mode, q in rec["sam"].items():
        yield mode, Polygon(*q), p, [0, 0], None


def development(packet, roles, mode):
    if mode == "archive":
        records = {v["id"]: dict(**v, sam={}) for v in read(REF)["rows"]}
        starts = read(WORK.parent / "surface-roles" / "archive.json")
        for k, r in records.items():
            r["sam"]["raw"] = starts[k]["start"]
        for k, x in packet["extra"].items():
            records[k] = dict(g=packet["photos"][k]["g"], full=x, primary=x, sam={})
        return records
    if mode == "local":
        return {}
    data = read(DEV)
    recs = data["rows"]
    for r in recs.values():
        r["sam"] = {}
    for r in data["raw"]:
        recs[r["id"]]["sam"][r["mode"]] = r["start"]
    return recs


def bank(mode):
    return WORK / (mode + ".json")


def record(mode):
    return OUT / (mode + "-lock.json")


def collect(mode):
    verify()
    cv2.setNumThreads(1)
    packet = read(INPUT)
    roles = read(SPLIT)["roles"]
    dev = development(packet, roles, mode)
    keys = list(dev if dev else packet["rows"])
    out = []
    for i, k in enumerate(keys):
        scene = packet["photos"][k]
        g = scene["g"]
        im = field(scene, roles[k] == "setback")
        neighbours = others(packet["rows"], packet["rows"][k]) if mode == "local" else []
        cache = {}
        for action, p, y, shift, mask in jobs(k, dev, roles, packet):
            if p.wkb not in cache:
                cache[p.wkb] = list(geom.generate(p, g))
            candidates = cache[p.wkb]
            options = []
            for m in candidates:
                obs = geom.material(im, m, g, shift, mask)
                veto = safety(p, m.shape, g, neighbours) or (
                    "image limit" if obs["clipped"] else ""
                )
                a = dict(
                    kind=m.family,
                    shape=dump(m.shape),
                    geometry=m.geometry,
                    appearance=obs,
                    veto=veto,
                )
                if mode == "fit":
                    more = m.added.area
                    inside = (m.added & y).area
                    after = m.shape.hausdorff_distance(y) * g
                    a.update(
                        precision=inside / max(more, 0.01),
                        outside=(more - inside) * g * g,
                        error=after,
                    )
                options.append(a)
            case = dict(key=k, role=roles[k], mode=action, g=g, start=dump(p), options=options)
            if y is not None:
                case["truth"] = dump(y)
                case["initial"] = p.hausdorff_distance(y) * g
            out.append(case)
        if i % 10 == 0:
            print(mode, i, k, len(out), sum(len(w["options"]) for w in out), flush=True)
    seal(bank(mode), out)
    extra = [REF, WORK.parent / "surface-roles" / "archive.json"] if mode == "archive" else []
    seal(record(mode), dict(files=files(__file__, geom.__file__, SPLIT, bank(mode), *extra)))
    print(mode, len(keys), Counter(r["mode"] for r in out))


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        if mode not in {"fit", "archive", "local"}:
            raise ValueError(mode)
        collect(mode)
