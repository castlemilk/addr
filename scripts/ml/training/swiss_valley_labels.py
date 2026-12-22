"""Project surveyed 3D roof faces onto same-year SwissIMAGE tiles. Heights are teachers only."""

import hashlib
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

MANIFEST = Path(__file__).resolve().parents[1] / "data/fold-model/bern-2021-valley-sources.json"
GML_ID = "{http://www.opengis.net/gml}id"


def verify(path, spec):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"Source checksum changed for {path.name}")


def sources(folder, *, fetch=False):
    """Verify each pinned official source; optionally obtain missing local files."""
    from shutil import copyfileobj
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    manifest = json.loads(MANIFEST.read_bytes())
    files = {
        "bern.citygml.zip": manifest["buildings"],
        **{k + ".tif": v for k, v in manifest["tiles"].items()},
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in files.items():
        path = folder / name
        if not path.is_file() and fetch:
            with NamedTemporaryFile(dir=folder, delete=False) as temp:
                pending = Path(temp.name)
            try:
                with urlopen(spec["url"], timeout=90) as response, pending.open("wb") as output:
                    copyfileobj(response, output)
                verify(pending, spec)
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        verify(path, spec)


def ensure_partitions(folder):
    from ..scene_training import atomic_json

    manifest = json.loads(MANIFEST.read_bytes())
    receipt = folder / "survey-partitions.json"
    src = manifest["buildings"]["sha256"]
    if manifest.get("triangulatedSubsetOnly"):
        src += "-triangulated-buildings-only"
    verify(folder / "bern.citygml.zip", manifest["buildings"])

    def fingerprints():
        return {
            key: hashlib.sha256((folder / (key + ".roofs.json")).read_bytes()).hexdigest()
            for key in manifest["tiles"]
        }

    if receipt.is_file() and all(
        (folder / (k + ".roofs.json")).is_file() for k in manifest["tiles"]
    ):
        if json.loads(receipt.read_bytes()) == {"source": src, "partitions": fingerprints()}:
            return
    partition(folder)
    atomic_json(receipt, {"source": src, "partitions": fingerprints()})


def partition(folder):
    """Keep complete roofs in one tile; omit buildings crossing a split or image boundary."""
    manifest = json.loads(MANIFEST.read_bytes())
    source = folder / "bern.citygml.zip"
    verify(source, manifest["buildings"])
    tiles = {tile: [] for tile in manifest["tiles"]}
    with zipfile.ZipFile(source) as archive, archive.open(archive.namelist()[0]) as stream:
        for _, building in ElementTree.iterparse(stream, events=("end",)):
            if not building.tag.endswith("}Building"):
                continue
            triangles = []
            unsupported = []
            for ring in building.findall(".//{*}RoofSurface//{*}Polygon/{*}exterior//{*}posList"):
                points = np.fromstring(ring.text, sep=" ").reshape(-1, 3)
                if len(points) != 4 or not np.allclose(points[0], points[-1], rtol=0, atol=0.001):
                    unsupported.append(points)
                else:
                    triangles.append(points[:3])
            ident = building.attrib[GML_ID]
            building.clear()
            if unsupported:
                xy = np.concatenate(triangles + unsupported)[:, :2]
                tile = np.floor(xy.min(axis=0) / 1000).astype(int)
                local = xy - tile * 1000
                if f"{tile[0]}-{tile[1]}" in tiles and local.min() > 3 and local.max() < 997:
                    if manifest.get("triangulatedSubsetOnly"):
                        # Exclude the entire building before sampling. Never omit an individual plane.
                        print("Excluded non-triangulated building", ident, flush=True)
                        continue
                    raise ValueError(
                        f"Expected triangulated swissBUILDINGS3D roof surfaces on {ident}"
                    )
                continue
            if not triangles:
                continue
            tri = np.round(triangles, 3)
            uv = tri[:, 1:, :] - tri[:, :1, :]
            normals = np.cross(uv[:, 0], uv[:, 1])
            tri = tri[np.abs(normals[:, 2]) > 0.08]
            if not len(tri):
                continue
            xy = tri[:, :, :2].reshape(-1, 2)
            tile = np.floor(xy.min(axis=0) / 1000).astype(int)
            key = f"{tile[0]}-{tile[1]}"
            local = xy - tile * 1000
            if key in tiles and local.min() > 3 and local.max() < 997:
                # Store in tile coordinates to make the registration explicit and compact.
                tri[:, :, :2] -= tile * 1000
                tiles[key].append([ident, tri.round(3).tolist()])
    for key, buildings in tiles.items():
        (folder / (key + ".roofs.json")).write_text(json.dumps(buildings, separators=(",", ":")))
    print("Registered complete roofs by tile", {k: len(v) for k, v in tiles.items()}, flush=True)


def roof_heights(xy, triangles):
    """Upper visible surface at each point, ignoring wall, soffit and hidden planes."""
    flat = xy.reshape(-1, 2)
    z = np.full(len(flat), -np.inf)
    grade = np.zeros((len(flat), 2))
    for a, b, c in triangles:
        low, high = np.minimum(np.minimum(a, b), c)[:2], np.maximum(np.maximum(a, b), c)[:2]
        ids = np.flatnonzero(((flat >= low - 1e-6) & (flat <= high + 1e-6)).all(axis=1))
        if not len(ids):
            continue
        basis = np.stack((b[:2] - a[:2], c[:2] - a[:2]))
        if abs(np.linalg.det(basis)) < 0.08:
            continue
        inv = np.linalg.inv(basis)
        uv = (flat[ids] - a[:2]) @ inv
        in_tri = (uv.min(axis=1) >= -1e-7) & (uv.sum(axis=1) <= 1.0000001)
        dz = np.array([b[2] - a[2], c[2] - a[2]])
        h = a[2] + uv @ dz
        update = in_tri & (h > z[ids])
        z[ids[update]] = h[update]
        grade[ids[update]] = inv @ dz
    return z.reshape(xy.shape[:-1]), grade.reshape(xy.shape)


def classify(points, triangles):
    """A valley has two inward falling planes and a continuous surveyed seam.

    Compare analytic heights and gradients on both sides at nine stations. A jump
    in height is a step, even when the slopes on either side resemble a trough.
    Near a boundary, an occluded plane, or a mixed seam we leave the label unknown.
    Input XY and heights are in metres; the classes are other, valley and step.
    """
    delta = points[:, 1] - points[:, 0]
    length = np.linalg.norm(delta, axis=1)
    axes = delta / np.maximum(length[:, None], 1e-8)
    normal = np.stack((-axes[:, 1], axes[:, 0]), axis=1)
    centers = points[:, :1] + np.linspace(0.10, 0.90, 9)[None, :, None] * delta[:, None]
    offsets = np.array([-1.0, -0.65, -0.40, -0.20, 0, 0.20, 0.40, 0.65, 1.0])
    samples = centers[:, :, None] + normal[:, None, None] * offsets[None, None, :, None]
    height, grads = roof_heights(samples, triangles)
    good = np.isfinite(height).all(axis=2)
    height = np.where(np.isfinite(height), height, 0)
    across = (grads * normal[:, None, None]).sum(axis=-1)
    # A level change is a jump between adjacent samples after accounting for local pitch.
    dz = np.diff(height, axis=2)
    residual = abs(dz - np.diff(offsets) * (across[:, :, 1:] + across[:, :, :-1]) / 2)
    jump = residual.max(axis=2)
    left, right = across[:, :, 0], across[:, :, -1]
    difference = right - left
    # Intersect the two flanking planes. The meeting point must be near the actual RGB line.
    cross = (height[:, :, 0] + left - height[:, :, -1] + right) / np.where(
        abs(difference) > 0.01, difference, 1
    )
    valley = (left < -0.08) & (right > 0.08) & (abs(cross) <= 0.60) & (jump < 0.15)
    step = jump > 0.42
    other = ((abs(difference) < 0.09) | (difference < -0.15)) & (jump < 0.15)
    usable = good.sum(axis=1)
    labels = np.full(len(points), -1, int)
    for label, evidence in enumerate((other, valley, step)):
        labels[(usable >= 5) & ((evidence & good).sum(axis=1) >= 0.75 * usable)] = label
    return labels


if __name__ == "__main__":
    import argparse

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("--manifest", type=Path, default=MANIFEST)
    args.add_argument("--fetch", action="store_true")
    config = args.parse_args()
    MANIFEST = config.manifest
    if config.fetch:
        sources(config.folder, fetch=True)
    ensure_partitions(config.folder)
