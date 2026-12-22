"""Independent replay on the two earlier, geographically disjoint test archives."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import torch
from shapely import from_wkb, from_wkt

from ..roof_section_relief import relief
from .collect_contact_rows import before, collect_row
from .contact_heights import obtain
from .section_colour_samples import wide_chips
from .section_contact_data import CACHE, DEST, OUT, WORK, digest, large, read, write

DIR = WORK / "backtest"
ARCHIVES = {"replication": "replication", "confirm": "confirmation"}


def context(key):
    root = CACHE / ARCHIVES[key]
    info = read(root / "manifest.json")
    old = read(OUT / (key + "-predictions.json"))
    paths = {Path(p).name[:9]: Path(p) for p in read(root / "plan.json")["paths"]}
    if (
        info["plan"] != digest(root / "plan.json")
        or old["scale"] != digest(OUT / "scale.json")
        or old["manifest"] != digest(root / "manifest.json")
    ):
        raise ValueError("Bad archive")
    return root, info["tiles"], paths, old["rows"]


def prepare(job):
    t, checks, _, _, path, root = job
    src = root / (t + "-inputs.json")
    if digest(src) != checks[1] or digest(root / (t + ".npy")) != checks[0]:
        raise ValueError("Changed broad input")
    surface = obtain(t)
    data = read(src)
    if digest(path) != data["source"]:
        raise ValueError("Changed photo frame")
    tmp = DIR / (t + ".npz")
    if tmp.exists():
        return surface
    pixels = wide_chips((t, path, src))
    mesh = dict(read(path))
    lookup = {}
    for r in data["items"]:
        if not r["q"]:
            continue
        p = large.surface(mesh[r["uid"]], np.zeros(2), 0.125)[0][2].simplify(0.96)
        lookup[r["uid"]] = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120) * 0.125
    np.savez(tmp, chips=pixels, **lookup)
    return surface


def extract(key, models, device):
    root, jobs, paths, previous = context(key)
    repeated = {
        r["uid"]
        for g in ("fit", "validation", "fresh")
        for r in read(WORK / (g + "-contact.json"))["rows"]
    }
    if repeated.intersection(r["uid"] for r in previous):
        raise ValueError("Repeated building")
    sources = {}
    k = 0
    with ThreadPoolExecutor(3) as pool:
        for item in pool.map(prepare, [(*job, paths[job[0]], root) for job in jobs]):
            t = item["tile"]
            sources[t] = item
            source = root / (t + "-inputs.json")
            rows = read(source)
            stem = DIR / (t + "-contact.json")
            if stem.exists():
                k += len(rows["items"])
                continue
            g = 0.125
            f = np.load(DIR / (t + ".npz"))
            rgb = f["chips"]
            x = np.load(root / (t + ".npy"))
            e = before.choices.responses(x, models[0])
            a = before.select.votes(
                e,
                np.concatenate(
                    [
                        before.pixels.predict(models[1], v, device)
                        for v in np.array_split(rgb, 1 + len(rgb) // 512)
                    ]
                ),
            )
            z = None
            if "path" in item:
                with rasterio.open(item["path"]) as src:
                    z = src.read(1, masked=True).astype("f4").filled(np.nan)
            i = 0
            cache = []
            for j, r in enumerate(rows["items"]):
                old = previous[k]
                uid = r["uid"]
                if old["uid"] != uid or old["tile"] != t:
                    raise ValueError("Bad replay order")
                other = [from_wkb(s) for name, s in rows["neighbours"][uid] if name != uid]
                p = from_wkt(r["p"])
                section = slice(i, i + len(r["q"]))
                args = p, r["edges"], r["q"]
                _, b = before.evaluate(*args, a[section], x[section], g, models, neighbours=other)
                if bool(b["accepted"]) != bool(old["after"]):
                    raise ValueError("Earlier forecast changed")
                b["accepted"] = old["after"]
                data, vec = collect_row(
                    key, uid, t, j, *args, x[section], a[section], rgb[section], g, other, b
                )
                h = (
                    relief(z, p, data["ring"], g, f[uid])
                    if z is not None and vec is not None
                    else None
                )
                cache.append(
                    dict(
                        **data,
                        features=vec.tolist() if vec is not None else None,
                        relief=h.tolist() if h is not None else None,
                    )
                )
                k += 1
                i = section.stop
            if len(x) != i:
                raise ValueError("Missed frame")
            write(stem, cache)
            if len(sources) % 8 == 0:
                print(key, len(sources), k, flush=True)
    if k != len(previous):
        raise ValueError("Incomplete archive")
    write(
        DEST / (key + "-data.json"),
        dict(
            surfaces=sources,
            files={t: digest(DIR / (t + "-contact.json")) for t in sources},
            rows=k,
        ),
    )


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    models = before.load()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    models[1].to(dev)
    for key in ARCHIVES:
        extract(key, models, dev)
