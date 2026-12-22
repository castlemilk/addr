"""Rebuild this experiment from the archived parent, Vicmap tiles and survey photos."""

import sys
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from .mooroolbark_vicmap_corpus import Archive
from .reserve_eave_layers import OUT, WORK, digest, read


def register_crop():
    meta = read(OUT / "wide.json")
    entry = {k: meta[k] for k in ("id", "bounds")}
    key = meta["id"] + ".png"
    folder = WORK / "chips"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / key
    if not path.exists():
        with TemporaryDirectory() as directory:
            temp = Path(directory)
            if (
                not Archive().chip(entry, workspace=temp)
                or entry["chipSha256"] != meta["chipSha256"]
            ):
                raise ValueError("Cannot reproduce archived Vicmap pixels")
            with path.open("xb") as out:
                out.write((temp / "chips" / key).read_bytes())
    if digest(path) != meta["chipSha256"]:
        raise ValueError("Cached image differs from original")


if __name__ == "__main__":
    register_crop()
    for step in ["reserve", "freeze", "score", "stable", "judge", "challenge", "gate", "gallery"]:
        run([sys.executable, "-B", "-m", f"scripts.ml.training.{step}_eave_layers"], check=True)
