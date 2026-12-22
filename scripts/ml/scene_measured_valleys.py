"""Use a scene's registered surface grid when one is available for the valley trial."""

import hashlib
import io
import json

import numpy as np

from . import measured_valley_branches as measured
from . import missing_valley_release as aerial


def read_surface(directory, image_digest):
    """The manifest binds a metre-height NumPy grid to its aerial using pixel-centre registration."""
    manifest = directory / "roof-surface.json"
    if not manifest.is_file():
        return None
    spec = json.loads(manifest.read_bytes())
    if spec["imageSha256"] != image_digest or not spec.get("source"):
        raise ValueError("Roof surface does not identify this aerial and acquisition")
    content = (directory / "roof-surface.npy").read_bytes()
    if hashlib.sha256(content).hexdigest() != spec["heightSha256"]:
        raise ValueError("Registered roof surface changed")
    grid = np.load(io.BytesIO(content), allow_pickle=False)
    origin = np.asarray(spec["originImagePx"], dtype=float)
    cell = float(spec["cellMetres"])
    if (
        grid.ndim != 2
        or grid.dtype.kind not in "fiu"
        or origin.shape != (2,)
        or not np.isfinite(origin).all()
        or not 0.12 <= cell <= 1.05
    ):
        raise ValueError("Invalid metre-height grid registration")
    return grid, origin, cell, spec


def predict(photo, roof, g, surface):
    aerial.registered()
    grid, origin, cell, spec = surface
    parent, options = aerial.previous.compute(
        photo, roof, g, aerial.edge.baseline.predict(photo, roof, g), compare=True
    )
    # Only use measured inference on buildings covered by this grid.
    corners = (np.asarray(roof.bounds).reshape(2, 2) - origin) * g / cell
    covered = (corners[0] >= -0.5).all() and (
        corners[1] <= np.asarray(grid.shape[::-1]) - 0.5
    ).all()
    if not covered or measured.roof_patch(grid, roof, g, origin, cell) is None:
        layer = aerial.compute(photo, roof, g, parent, [q["points"] for q in options])
        return {**layer, "valleyEvidence": "aerial", "heightSource": None}
    layer = measured.predict(parent, roof, g, grid, origin, cell, [q["points"] for q in options])
    return {
        **layer,
        "heightSource": {
            "source": spec["source"],
            "sha256": spec["heightSha256"],
            "cellMetres": cell,
        },
        "valleyEvidence": "measured roof faces",
    }
