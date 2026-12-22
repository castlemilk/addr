"""Reserve geographically distinct paired aerials and hold surveyed answers outside inference."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform, translate
from shapely.geometry import Polygon

from .. import small_roof_elbows, stepped_roof
from ..roof_skeleton_events import bounded_solver
from . import swiss_valley_labels as survey
from .audit_raised_valleys import REPORT, WORK
from .heldout_valley_roofs import surveyed_valleys
from .register_stepped_pairs import register
from .score_stepped_roofs import drawn, folded, outline, review, shell
from .small_eave_returns import digest, read, write
from .stepped_roof_samples import G, seam_labels
from .train_valleys import register_eaves

# Enrol by survey morphology before predictions. No interior geometry accompanies an input.
QUOTAS = {
    "fit": (45, 36, 28),
    "calibrate": (37, 30, 24),
    "burgdorf": (44, 32, 24),
    "spiez": (44, 32, 24),
    "fribourg": (44, 32, 24),
    "winterthur": (44, 32, 24),
    "aarau": (44, 32, 24),
    "rankfit": (95, 30, 20),
    "luzern": (44, 32, 24),
    "schaffhausen": (44, 32, 24),
    "stgallen": (40, 22, 18),
    "zug": (40, 22, 18),
    "biel": (40, 22, 18),
    "baden": (32, 18, 14),
    "uster": (32, 18, 14),
    "basel": (32, 18, 14),
    "baden-extra": (12, 8, 8),
    "uster-extra": (12, 8, 8),
    "basel-extra": (12, 8, 8),
}


def restore(source_file=None):
    """Download the checksum-pinned public sources for an uncached checkout."""
    from shutil import copyfileobj
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    sources = read(source_file or REPORT / "sources.json")
    directories = {}
    for tile, entry in sources.items():
        folder = Path(entry["folder"])
        directories.setdefault(folder, []).append(tile)
        folder.mkdir(parents=True, exist_ok=True)
        for path, spec in [
            (folder / "bern.citygml.zip", entry["survey"]),
            (folder / (tile + ".tif"), entry["primary"]),
            (WORK / "second" / (tile + ".tif"), entry["second"]),
        ]:
            if not path.is_file():
                path.parent.mkdir(exist_ok=True, parents=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    pending = Path(tmp.name)
                try:
                    with urlopen(spec["url"], timeout=90) as response, pending.open("wb") as out:
                        copyfileobj(response, out)
                    survey.verify(pending, spec)
                    pending.replace(path)
                finally:
                    pending.unlink(missing_ok=True)
            survey.verify(path, spec)
    for folder, needed in directories.items():
        source = sources[needed[0]]["survey"]
        receipt = folder / "survey-partitions.json"
        prior = read(receipt) if receipt.is_file() else {}
        existing = prior.get("partitions", {}) if prior.get("source") == source["sha256"] else {}
        if all(
            (folder / (t + ".roofs.json")).is_file()
            and digest(folder / (t + ".roofs.json")) == existing.get(t)
            for t in needed
        ):
            continue
        tiles = {t: {} for t in existing} | {t: sources[t]["primary"] for t in needed}
        manifest = WORK / "sources" / (needed[0] + ".json")
        write(manifest, dict(buildings=source, tiles=tiles))
        with patch.object(survey, "MANIFEST", manifest):
            survey.ensure_partitions(folder)


def sample(tile, entry, *, excluded_ids=()):
    cv2.setNumThreads(1)
    folder = Path(entry["folder"])
    split = entry["split"]
    dest = WORK / split
    dest.mkdir(exist_ok=True, parents=True)
    counts = [0, 0, 0]
    primary = folder / (tile + ".tif")
    second = WORK / "second" / (tile + ".tif")
    survey.verify(primary, entry["primary"])
    survey.verify(second, entry["second"])
    parts = read(folder / "survey-partitions.json")
    part = folder / (tile + ".roofs.json")
    assert parts["source"] == entry["survey"]["sha256"] and parts["partitions"][tile] == digest(
        part
    )
    raw = read(part)
    inputs = []
    answers = {}
    with rasterio.open(primary) as first, rasterio.open(second) as other:
        assert (
            first.width == other.width == first.height == other.height == 10000
            and first.transform == other.transform
        )
        for uid, mesh in sorted(
            raw, key=lambda r: hashlib.sha256(("drainage-v3/" + r[0]).encode()).digest()
        ):
            if uid in excluded_ids:
                continue
            tri = np.asarray(mesh)
            if len(tri) > 240:
                continue
            ring = union_all([Polygon(t[:, :2]) for t in tri])
            if ring.geom_type != "Polygon" or not ring.is_valid or not 45 < ring.area < 750:
                continue
            xy = np.asarray(ring.exterior.coords)
            if not ((xy > 6) & (xy < 994)).all() or np.ptp(xy, axis=0).max() > 48:
                continue
            valleys = surveyed_valleys(tri)
            seams = None
            if valleys:
                group = 0
            else:
                seams = seam_labels(tri)
                group = 1 if any(y == 2 for _, y in seams) else 2
            if counts[group] >= QUOTAS[split][group]:
                if np.all(np.array(counts) >= QUOTAS[split]):
                    break
                continue
            if seams is None:
                seams = seam_labels(tri)
            lo = np.floor((np.array([xy[:, 0].min(), 1000 - xy[:, 1].max()]) - 5) / G).astype(int)
            hi = np.ceil((np.array([xy[:, 0].max(), 1000 - xy[:, 1].min()]) + 5) / G).astype(int)
            w, h = hi - lo
            window = Window(*(lo * G * 10), w * G * 10, h * G * 10)

            def band(r, window=window, dims=(3, h, w)):
                return np.moveaxis(
                    r.read((1, 2, 3), window=window, out_shape=dims, resampling=Resampling.average),
                    0,
                    2,
                )

            rgb = band(first)
            im = Image.fromarray(rgb)
            paired, meta = register(rgb, band(other), G)
            if paired:
                pf = dest / (uid + "-paired.png")
                paired.save(pf)
                meta["sha256"] = digest(pf)
            poly = affine_transform(
                ring, [1 / G, 0, 0, -1 / G, -lo[0] - 0.5, 1000 / G - lo[1] - 0.5]
            )
            dx, dy = register_eaves(im, poly, G)
            origin = np.array([dx - lo[0] - 0.5, dy + 1000 / G - lo[1] - 0.5])
            ref = translate(poly, dx, dy)
            seed = ref.simplify(1.10 / G, preserve_topology=True)
            file = dest / (uid + ".png")
            im.save(file)
            inputs.append(
                dict(id=uid, tile=tile, g=G, photo=digest(file), pair=meta, **outline(seed))
            )
            answers[uid] = dict(
                **outline(ref),
                group=["valley", "step", "control"][group],
                valleys=[(np.array(line) * [1 / G, -1 / G] + origin).tolist() for line in valleys],
                seams=[((q * [1 / G, -1 / G] + origin).tolist(), y) for q, y in seams],
                pixelOrigin=origin.tolist(),
            )
            counts[group] += 1
    print(split, tile, counts, flush=True)
    return inputs, answers


def collect(split, source_file=None):
    src = [
        (tile, e)
        for tile, e in read(source_file or REPORT / "sources.json").items()
        if e["split"] == split
    ]
    with ProcessPoolExecutor(max_workers=min(4, len(src))) as pool:
        sets = list(pool.map(sample, *zip(*src, strict=True)))
    write(WORK / split / "inputs.json", [q for rows, _ in sets for q in rows])
    write(WORK / split / "answers.json", {k: v for _, ans in sets for k, v in ans.items()})
    write(
        REPORT / (split + "-roster.json"),
        dict(
            inputs=digest(WORK / split / "inputs.json"),
            tiles=sorted(t for t, e in src),
            photos={q["id"]: q["photo"] for rows, _ in sets for q in rows},
        ),
    )


def photographs(folder, row):
    uid = row["id"]
    file = folder / (uid + ".png")
    if digest(file) != row["photo"]:
        raise ValueError("Primary aerial changed")
    im = Image.open(file).convert("RGB")
    paired = []
    if row["pair"]["accepted"]:
        second = folder / (uid + "-paired.png")
        if digest(second) != row["pair"]["sha256"]:
            raise ValueError("Second aerial changed")
        paired = [Image.open(second).convert("RGB")]
    return im, paired


def draw(job):
    cv2.setNumThreads(1)
    folder, row, replay = job
    uid, g = row["id"], row["g"]
    im, views = photographs(folder, row)
    if replay:
        # These eaves are the actual previous drawings, including the improved elbows.
        baseline = read(folder / "predictions" / (uid + "-after.json"))
        poly = shell(baseline)
    else:
        p, a = small_roof_elbows.refine(im, shell(row), g)
        poly, _ = stepped_roof.refine(im, p, g, views=views, prior_method=a["method"])
    with bounded_solver():
        graph = review(im, poly, g, folded(im, poly, g), views)
    if replay and drawn(graph) != baseline["valleys"]:
        raise ValueError("The reconstructed baseline differs from its frozen drawing")
    dest = WORK / ("replay84" if replay else folder.name) / "graphs" / (uid + ".json")
    write(dest, dict(g=g, **outline(poly), graph=graph))
    return uid


def frozen_graphs(split):
    from .stepped_roof_samples import WORK as EARLIER

    replay = split == "replay84"
    folder = EARLIER / "confirmation" if replay else WORK / split
    rows = read(folder / "inputs.json")
    if replay:
        views = read(folder / "views.json")
        rows = [{**row, "pair": views[row["id"]]} for row in rows]
        write(WORK / split / "inputs.json", rows)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for n, _ in enumerate(pool.map(draw, [(folder, r, replay) for r in rows]), 1):
            if n % 60 == 0:
                print(split, "frozen", n, flush=True)
    write(
        REPORT / (split + "-baseline-seal.json"),
        {r["id"]: digest(WORK / split / "graphs" / (r["id"] + ".json")) for r in rows},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("restore", "sample", "draw"))
    p.add_argument("split", nargs="?")
    p.add_argument(
        "--sources", type=Path, help="Use a separate pinned source manifest for a new panel"
    )
    args = p.parse_args()
    if args.action == "restore":
        restore(args.sources)
    elif args.action == "sample":
        collect(args.split, args.sources)
    else:
        frozen_graphs(args.split)
