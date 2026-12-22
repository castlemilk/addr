"""Cache the three standard prompts in a separate new directory."""

from pathlib import Path
from unittest.mock import patch

from . import sam_corner_anchors as sam
from .reserve_roof_context import SPLIT, WORK, read


def main():
    batch = read(SPLIT)["groups"]["challenge"]
    pairs = [(r["sha"], Path(r["photo"])) for r in batch]
    with patch.object(sam, "CACHE", WORK / "masks"), patch.object(sam, "images", lambda: pairs):
        sam.main()


if __name__ == "__main__":
    main()
