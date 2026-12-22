"""Reserve geographically separate data for the contact decision.

Only the generator creates masked cases and their references. The training and
prediction scripts access these through different readers.
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from shapely import from_wkb

from .lower_section_neighbours import locations
from .predict_shadow_eaves import write
from .section_rank_data import CACHE, OUT, bank, digest, large, read

WORK = CACHE / "contact"
DEST = OUT / "contact"
SPLITS = ("fit", "validation", "fresh")
SCALE = 0.125


def reserve():
    used = set()
    seen = set()
    for group in bank.GROUPS:
        for _, r in bank.roster(group):
            seen.add(r["input"]["id"])
            used.add(r["input"]["tile"])
    for r in read(bank.WORK / "additional.json")["data"]:
        used.add(r["tile"])
        seen.add(r["uid"])
    used.update(p.name[:9] for root in large.TILES for p in Path(root).glob("*.roofs.json"))
    for previous in (large.DIR, CACHE / "confirmation", CACHE / "replication"):
        if (previous / "plan.json").exists():
            used.update(Path(p).name[:9] for p in read(previous / "plan.json")["paths"])
        for t, *_ in read(previous / "manifest.json")["tiles"]:
            used.add(t)
            seen.update(r["uid"] for r in read(previous / (t + "-inputs.json"))["items"])
    pool = {}
    for t, entries in locations().items():
        if t in used:
            continue
        for p in sorted(entries):
            other = p.parent / "survey-partitions.json"
            photo = p.with_name(t + ".tif")
            if not (other.exists() and photo.exists() and p.name == t + ".roofs.json"):
                continue
            if read(other)["partitions"].get(t) != digest(p):
                continue
            with rasterio.open(photo) as src:
                if src.res == (0.1, 0.1) and src.crs.to_epsg() == 2056:
                    pool[t] = str(p)
                    break
    order = sorted(pool, key=lambda key: hashlib.sha256(("contact-v1/" + key).encode()).digest())
    if len(order) < 60:
        raise ValueError("Insufficient reserved tiles")
    splits = dict(fit=order[:32], validation=order[32:48], fresh=order[48:])
    WORK.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    plan = dict(
        tiles=pool,
        groups=splits,
        excluded=sorted(seen),
        oldTiles=sorted(used),
        prior=digest(OUT / "scale.json"),
        source=digest(Path(large.__file__)),
    )
    path = WORK / "plan.json"
    if path.exists() and plan != read(path):
        raise ValueError("Allocation changed")
    write(path, plan)
    return plan


def paths(t):
    return [WORK / (t + tail) for tail in (".npy", "-inputs.json", "-labels.json")]


def generate(t):
    plan = read(WORK / "plan.json")
    p = Path(plan["tiles"][t])
    if not read(p):
        return None
    if (WORK / (t + "-stamp.json")).exists():
        mark = read(WORK / (t + "-stamp.json"))
        if mark["plan"] == digest(WORK / "plan.json") and mark["result"][1] == [
            digest(q) for q in paths(t)
        ]:
            return mark["result"]
    try:
        result = large.tile_batch((p, set(plan["excluded"])), output=WORK)
    except ValueError as e:
        if "need at least one array to concatenate" not in str(e):
            raise
        result = empty_tile(p, set(plan["excluded"]))
    if result:
        write(WORK / (t + "-stamp.json"), dict(plan=digest(WORK / "plan.json"), result=result))
    return result


def empty_tile(path, omit):
    """The earlier exporter cannot stack zero feature rows. Verify and retain those controls."""
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    from shapely.affinity import translate

    t = path.name[:9]
    photo = path.with_name(t + ".tif")
    records = []
    truth = []
    frames = {}
    with rasterio.open(photo) as raster:
        for uid, mesh in read(path):
            if uid in omit or len(mesh) > 240:
                continue
            levels = large.surface(mesh, np.zeros(2), SCALE)
            policy, full = large.classify(levels, SCALE)
            if policy != "intact" or len(levels) != 1:
                raise ValueError("Ambiguous empty tile")
            p = levels[0][2].simplify(0.96)
            lo = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120)
            hi = np.ceil(np.array(p.bounds[2:]) + [0, 8000] + 120)
            if (
                min(lo) < 0
                or max(hi) > 8000
                or max(hi - lo) * SCALE > 84
                or not 45 < full.area * SCALE**2 < 900
            ):
                continue
            w, h = map(int, hi - lo)
            rgb = np.moveaxis(
                raster.read(
                    (1, 2, 3),
                    window=Window(*(lo * 1.25), w * 1.25, h * 1.25),
                    out_shape=(3, h, w),
                    resampling=Resampling.average,
                ),
                0,
                2,
            ).copy()
            off = np.array([0, 8000]) - lo - 0.5
            origin = off + large.register_eaves(Image.fromarray(rgb), translate(p, *off), SCALE)
            p = translate(p, *origin)
            if bank.roof.offers(p, rgb, SCALE):
                raise ValueError("Unexpected candidate")
            frames[uid] = (origin, np.array([w, h]), SCALE)
            records.append(
                dict(
                    uid=uid,
                    tile=t,
                    p=p.wkt,
                    sha=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    q=[],
                    edges=[],
                )
            )
            truth.append(dict(kind="intact", uid=uid, reference=p.wkt))
    others, stamp = large.mapped(path, frames)
    data, src, lab = paths(t)
    np.save(data, np.empty((0, 332), dtype="f4"))
    write(src, dict(items=records, neighbours=others, source=stamp, photo=digest(photo)))
    write(lab, truth)
    return t, [digest(v) for v in paths(t)], len(records), len(records)


def prepare():
    plan = reserve()
    print(
        "tiles", {k: len(v) for k, v in plan["groups"].items()}, "excluded", len(plan["excluded"])
    )
    ids = set(plan["excluded"])
    photos = set()
    with ProcessPoolExecutor(4) as pool:
        for g in SPLITS:
            rows = [x for x in pool.map(generate, plan["groups"][g]) if x]
            for t, *_ in rows:
                records = read(paths(t)[1])["items"]
                group_ids = {r["uid"] for r in records}
                hashes = {r["sha"] for r in records}
                if ids.intersection(group_ids) or photos.intersection(hashes):
                    raise ValueError("Repeated building or photo")
                ids.update(group_ids)
                photos.update(hashes)
            write(WORK / (g + ".json"), dict(plan=digest(WORK / "plan.json"), rows=rows))
            print(g, len(rows), sum(x[2] for x in rows), sum(x[3] for x in rows))


def manifest(g):
    if g not in SPLITS:
        raise ValueError("Unknown group")
    info = read(WORK / (g + ".json"))
    plan = read(WORK / "plan.json")
    if info["plan"] != digest(WORK / "plan.json") or plan["prior"] != digest(OUT / "scale.json"):
        raise ValueError("Reservation changed")
    if not set(r[0] for r in info["rows"]).issubset(plan["groups"][g]):
        raise ValueError("Unexpected tile")
    return info["rows"]


def inputs(t, checks):
    x, source, _ = paths(t)
    if digest(x) != checks[0] or digest(source) != checks[1]:
        raise ValueError("Changed input")
    a = read(source)
    other = {u: [from_wkb(b) for k, b in rows if k != u] for u, rows in a["neighbours"].items()}
    return a["items"], other, np.load(x, mmap_mode="r")


def labels(t, checks):
    target = paths(t)[2]
    if digest(target) != checks[2]:
        raise ValueError("Changed references")
    return read(target)


if __name__ == "__main__":
    prepare()
