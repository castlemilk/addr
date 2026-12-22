"""Recover a verified pair of registered roof crops when the tile archive is intermittent."""

import base64
import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image

from . import imagery_sources, query_small_eaves
from .scene_training import atomic_text


def digest(data):
    return hashlib.sha256(data).hexdigest()


def receipt(record):
    return digest(json.dumps(record, separators=(",", ":"), sort_keys=True).encode())


def read_pair(path, key, primary):
    try:
        record = json.loads(path.read_bytes())
        checksum = record.pop("checksum")
        if record["key"] != key or receipt(record) != checksum:
            return None
        images = []
        for entry in record["photos"]:
            data = base64.b64decode(entry["png"], validate=True)
            if digest(data) != entry["sha256"]:
                return None
            with Image.open(io.BytesIO(data)) as im:
                images.append(im.convert("RGB"))
        if len(images) != 2 or images[0].size != images[1].size:
            return None
        if primary and (
            tuple(primary["origin"]) != tuple(record["origin"])
            or primary["factor"] != record["factor"]
            or primary["image"].size != images[0].size
            or primary["image"].tobytes() != images[0].tobytes()
        ):
            return None
        return dict(
            image=images[0], views=images[1:], origin=record["origin"], factor=record["factor"]
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def for_scene(root, scene, photo, roof, g):
    optics = {}
    try:
        _, evidence = query_small_eaves.blind(
            root, scene, photo, roof, g, stepped=True, optics=optics
        )
    except OSError:
        evidence = {}
    if not scene.get("image_sha256") or not (scene.get("region") or {}).get("bounds"):
        return optics
    # The source photograph, georeferencing, supplied eave and registration algorithm
    # identify the sampling frame. Different archive configurations have separate snapshots.
    key = digest(
        json.dumps(
            [
                scene["image_sha256"],
                photo.size,
                scene["region"]["bounds"],
                g,
                roof.normalize().wkb_hex,
                digest(Path(query_small_eaves.__file__).read_bytes()),
                digest(Path(imagery_sources.__file__).read_bytes()),
                [os.getenv("ADDR_" + p + "_TILE_ARCHIVE") for p in ("GOOGLE", "VICMAP")],
            ],
            separators=(",", ":"),
        ).encode()
    )
    path = root / ".run/registered-roof-aerials" / key[:2] / (key + ".json")
    if len(optics.get("views", [])) != 1 or not evidence.get("secondAerial"):
        return read_pair(path, key, optics) or optics
    images = [optics["image"], *optics["views"]]
    if images[0].size != images[1].size or images[0].tobytes() == images[1].tobytes():
        return optics
    photos = []
    for image in images:
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        data = stream.getvalue()
        photos.append(dict(png=base64.b64encode(data).decode("ascii"), sha256=digest(data)))
    record = dict(
        key=key,
        origin=optics["origin"],
        factor=optics["factor"],
        photos=photos,
        registration=[evidence["tiles"], evidence["secondAerial"]["tiles"]],
    )
    record["checksum"] = receipt(record)
    try:
        # Only a complete verified pair replaces the snapshot, in a single atomic write.
        encoded = json.dumps(record, separators=(",", ":"))
        if not path.is_file() or path.read_bytes() != encoded.encode():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_text(path, encoded)
    except OSError:
        pass
    return optics
