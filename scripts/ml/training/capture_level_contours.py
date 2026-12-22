"""Identical SAM prompts on original native mosaics, no case labels."""

from pathlib import Path
from unittest.mock import patch

from . import sam_corner_anchors as sam
from .reserve_level_contours import CAT, WORK, read, verify

CACHE = WORK / "sam"


def main():
    verify()
    imgs = [(r["sha"], Path(r["photo"])) for r in read(CAT).values()]
    with patch.object(sam, "CACHE", CACHE), patch.object(sam, "images", lambda: imgs):
        sam.main()


if __name__ == "__main__":
    main()
