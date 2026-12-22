"""Build the three local address files together without replacing an installed release."""

import argparse
import tempfile
from pathlib import Path

import cv2

from . import explore_index, property_register, street_index
from .street_surface import RoadPhotos
from .vicmap_archive import ARCHIVE


def stage(target, *, study=False):
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new release directory. {target} already exists.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        release = Path(folder) / "release"
        release.mkdir(mode=0o700)
        register = release / street_index.REGISTER.name
        property_register.build(Path.cwd(), register)
        street_index.build(register, release / street_index.FRONTAGES.name, RoadPhotos(ARCHIVE))
        explore_index.build(release / explore_index.INDEX.name, study, local_register=register)
        release.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New, unused folder for this release")
    parser.add_argument("--study", action="store_true", help="Include the optional local tree height study")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        stage(args.directory, study=args.study)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"Built local register in {args.directory.resolve()}")
