"""Location of optional local Vicmap aerial tiles for frontage and tree studies."""

import os
from pathlib import Path

ARCHIVE = Path(
    os.environ.get("ADDR_VICMAP_TILE_ARCHIVE", "/Volumes/gamma-systems-2/addr-tiles/vicmap")
)
