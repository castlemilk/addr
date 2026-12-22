"""Reproduce original Fieldwork pixels and check finer, locally cached photographs of flagged commercial roofs."""

import argparse
import io
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import mapping, shape

from scripts.ml import (
    commercial_outline_corrections as co,
)
from scripts.ml import (
    fieldwork_review as fw,
)
from scripts.ml import (
    imagery_sources as hi,
)
from scripts.ml.training.common import pixel_size_m


class ArchiveTiles:
    workers = 2

    def __init__(self, path, zoom):
        self.path = path
        index = path / "tiles.db"
        # These are immutable published archives. Read active journals through normal SQLite locking.
        access = (
            "?mode=ro"
            if any(Path(str(index) + ext).exists() for ext in ("-wal", "-journal"))
            else "?mode=ro&immutable=1"
        )
        with closing(
            sqlite3.connect(index.resolve().as_uri() + access, uri=True)
        ) as db:
            self.tiles = {
                (x, y): (file, digest)
                for x, y, file, digest in db.execute(
                    "SELECT x,y,path,sha256 FROM tiles WHERE z=?", (zoom,)
                )
            }

    def record(self, z, x, y):
        row = self.tiles.get((x, y))
        return {"sha256": row[1]} if row else {"status": "not in archive"}

    def tile(self, z, x, y):
        row = self.tiles.get((x, y))
        if not row:
            return None
        raw = (self.path / row[0]).read_bytes()
        co.require(
            fw.sha256(raw) == row[1], "Archive tile differs from its recorded checksum"
        )
        return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))


def capture(folder, output, archive, selected, reviewer, allow_fine=True):
    snap = co.read(folder / "parent-items.json")
    co.require(
        (snap["project"], snap["origin"])
        == (fw.DEFAULT_PROJECT, fw.DEFAULT_REMOTE_URL),
        "Unexpected source",
    )
    sources = {}
    if allow_fine:
        for name, provider, z in [
            ("google", "google", 20),
            ("vicmap", "vicmap-aerial", 20),
            ("google", "google", 21),
        ]:
            if archive and (archive / name / "tiles.db").is_file() and z == 20:
                cache = ArchiveTiles(archive / name, z)
            else:
                cache = hi.TileCache(provider, offline=True)
            sources[(name, z)] = cache
    original_dir = output / "originals"
    original_dir.mkdir(parents=True, exist_ok=True)
    scenes = fw.Scenes(Path("."))
    results = []
    cases = [
        i
        for i in snap["items"]
        if (co.decision(i, reviewer) or {}).get("decision") == "needs_adjustment"
        and (not selected or i["metadata"]["addr"]["pfi"] in selected)
    ]
    co.require(
        cases
        and (
            not selected
            or set(selected) == {i["metadata"]["addr"]["pfi"] for i in cases}
        ),
        "Missing flagged parent",
    )
    for item in cases:
        meta = item["metadata"]["addr"]
        pfi = meta["pfi"]
        c = meta["crop"]
        x, y, w, h = (c[k] for k in ("x0", "y0", "width", "height"))
        scene = scenes.verify_image(meta["sceneId"])
        model = scene["model"]
        co.require(
            (model["image_sha256"], model["model_signature"])
            == (meta["base"]["imageSha256"], meta["base"]["modelSignature"]),
            "Base frame changed",
        )
        full = (x, y, w, h) == (0, 0, model["image_width"], model["image_height"])
        png = (
            scene["image"].read_bytes()
            if full
            else fw.crop_png(scene["image"], (x, y, w, h))
        )
        co.require(
            fw.sha256(png) == item["source"]["image"]["sha256"], "Hosted crop differs"
        )
        (original_dir / f"{pfi}.png").write_bytes(png)
        marks = {
            a["id"]: mapping(affine_transform(shape(a["geometry"]), [w, 0, 0, h, x, y]))
            for a in item["annotations"]
        }
        fw.write_json(
            original_dir / f"{pfi}.json",
            {
                "scene": meta["sceneId"],
                "crop": c,
                "targets": meta["targetIds"],
                "sourcePixelGeometry": marks,
            },
        )
        im = Image.open(scene["image"]).convert("RGB")
        wide = [
            max(0, x - 180),
            max(0, y - 180),
            min(im.width, x + w + 180),
            min(im.height, y + h + 180),
        ]
        coarse = np.array(im.crop(wide))
        mpp = pixel_size_m(model)
        refs = {}
        for (name, z), cache in sources.items():
            k = hi.choose_k(model, z)
            if k <= 1:
                continue
            mosaic = hi.reproject(model, cache, z, k=k, box=wide)
            ref = {
                "coverage": float(mosaic["valid"].mean()),
                "tiles": mosaic["tiles"],
                "grid_m": mpp / k,
                "zoom": z,
                "alignment_box": wide,
            }
            refs[f"{name}{z}"] = ref
            if ref["coverage"] != 1:
                continue
            reg, field = hi.check_registration(coarse, mosaic["image"], k, mpp)
            accepted = bool(field is not None and reg["local"]["accepted"])
            shifted = bool(
                accepted
                and (reg["local"]["median_shift_px"] or 0) >= hi.MIN_APPLY_SHIFT_PX
            )
            ref.update(alignment=reg, accepted=accepted, shift_applied=shifted)
            rgb = (
                hi.apply_field(mosaic["image"], field, k)
                if shifted
                else mosaic["image"]
            )
            left, top = (x - wide[0]) * k, (y - wide[1]) * k
            crop = Image.fromarray(rgb[top : top + h * k, left : left + w * k])
            filename = f"imagery-{pfi}-{name}{z}.png"
            crop.save(output / filename)
            ref.update(file=filename, sha256=fw.sha_file(output / filename))
        results.append(
            {
                "pfi": pfi,
                "source": model["image_sha256"],
                "crop": [x, y, x + w, y + h],
                "current_grid_m": mpp,
                "sources": refs,
            }
        )
    fw.write_json(output / "imagery-check.json", results)
    print(f"{len(results)} original crops verified in {original_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        help="Default is the run folder. Use a separate directory for any replay of a frozen run.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional published tile archive containing google/tiles.db and vicmap/tiles.db",
    )
    parser.add_argument("--reviewer", default="codex")
    parser.add_argument("--pfi", type=int, action="append")
    parser.add_argument("--original-only", action="store_true")
    a = parser.parse_args()
    dest = a.out or a.run
    if (dest / "stage" / "LATEST").exists():
        parser.error(
            "This run has a staged comparison. Use --out for a fresh image replay."
        )
    capture(a.run, dest, a.archive, a.pfi, a.reviewer, not a.original_only)
