"""Freeze the original ranker, aligned pixel votes and surrounding context."""

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from .section_colour_samples import chips
from .section_contact_data import OUT, SPLITS, WORK, digest, inputs, large, manifest, read, write


def rgb_zip(job):
    t, checks, *_ = job
    folder = WORK / "chips"
    stem = folder / (t + ".npy")
    mark = folder / (t + ".json")
    if mark.exists():
        m = read(mark)
        if m["source"] == checks[1] and digest(stem) == m["sha"]:
            return stem
    plan = read(WORK / "plan.json")
    mapfile = Path(plan["tiles"][t])
    mesh = dict(read(mapfile))
    data = read(WORK / (t + "-inputs.json"))
    photo = mapfile.with_name(t + ".tif")
    if digest(photo) != data["photo"]:
        raise ValueError("Different photo")
    parts = []
    cv2.setNumThreads(1)
    with rasterio.open(photo) as raster:
        prev = None
        for r in data["items"]:
            if not r["q"]:
                continue
            uid = r["uid"]
            if prev != uid:
                # Window only. Confirm byte for byte before reading any features.
                p = large.surface(mesh[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
                lo = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120)
                hi = np.ceil(np.array(p.bounds[2:]) + [0, 8000] + 120)
                w, h = map(int, hi - lo)
                win = Window(*(lo * 1.25), w * 1.25, h * 1.25)
                rgb = np.moveaxis(
                    raster.read(
                        (1, 2, 3), window=win, out_shape=(3, h, w), resampling=Resampling.average
                    ),
                    0,
                    2,
                ).copy()
                if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
                    raise ValueError("Bad crop")
                if not cv2.imwrite(
                    str(folder / (uid + ".png")), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
                ):
                    raise OSError("Could not store RGB")
                prev = uid
            parts.append(chips(rgb, r["q"], 0.125))
    np.save(stem, np.vstack(parts) if parts else np.empty((0, 32, 32, 3), dtype=np.uint8))
    write(mark, dict(source=checks[1], sha=digest(stem)))
    return stem


def run():
    import torch

    from .. import roof_section_choice as selector
    from .. import roof_section_detector as previous
    from .collect_section_choices import responses
    from .train_section_pixels import predict

    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net, ck, _ = previous.load()
    ck = ck.to(device)
    (WORK / "chips").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for g in SPLITS:
            for _ in range(200):
                if (WORK / (g + ".json")).exists():
                    break
                time.sleep(2)
            meta = manifest(g)
            prev = WORK / (g + "-votes.json")
            if prev.exists():
                rec = read(prev)
                if (
                    rec["source"] == digest(WORK / (g + ".json"))
                    and rec["model"] == digest(OUT / "scale.json")
                    and all(digest(WORK / (n + "-a.npy")) == h for n, h in rec["files"].items())
                ):
                    continue
            stats = {}
            for job, path in zip(meta, pool.map(rgb_zip, meta), strict=True):
                t, checks, *_ = job
                _, _, x = inputs(t, checks)
                rgb = np.load(path, mmap_mode="r")
                if not len(x):
                    file = WORK / (t + "-a.npy")
                    np.save(file, np.empty((0, 4)))
                    stats[t] = digest(file)
                    continue
                scores = responses(x, net)
                pixel = np.concatenate(
                    [predict(ck, rgb[i : i + 512], device) for i in range(0, len(x), 512)]
                )
                a = selector.votes(scores, pixel)
                if len(x) != len(rgb) or not np.isfinite(a).all():
                    raise ValueError("Unusable data")
                file = WORK / (t + "-a.npy")
                np.save(file, a)
                stats[t] = digest(file)
            write(
                WORK / (g + "-votes.json"),
                dict(
                    files=stats,
                    model=digest(OUT / "scale.json"),
                    source=digest(WORK / (g + ".json")),
                ),
            )
            print(g, len(stats), "tiles scored", flush=True)


if __name__ == "__main__":
    run()
