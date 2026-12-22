"""Preview adjoining pitched faces with junctions supported by two independent crease directions."""

from shapely import set_precision
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from . import pitch_outlet_model as model

VERSION = model.VERSION + "-study"
CARD = model.CARD
DIGEST = model.DIGEST
registered = model.registered


def _stable_eave(roof, g):
    grid_m = 0.0001
    stable = set_precision(roof, grid_m / g)
    if stable.geom_type != "Polygon" or stable.is_empty:
        return None
    if (
        len(stable.interiors) == len(roof.interiors)
        and stable.hausdorff_distance(roof) * g <= 0.001
    ):
        return stable
    # Projected triangles sometimes enclose a long slit with effectively zero area.
    # Its collapse can dominate boundary distance even when every real eave is intact.
    material = [r for r in roof.interiors if Polygon(r).area * g**2 > grid_m**2]
    original = Polygon(roof.exterior, material)
    if len(stable.interiors) != len(material) or stable.hausdorff_distance(original) * g > 0.001:
        return None
    return stable


def predict(image, roof, g):
    try:
        return model.predict_pair(image, roof, g)[1]
    except GEOSException:
        # Tangent face boundaries can produce an invalid tolerance band in floating point.
        # Rebuild from the same eave on a 0.1 mm grid; the displayed outline stays authoritative.
        stable = _stable_eave(roof, g)
        if stable is not None:
            try:
                return model.predict_pair(image, stable, g)[1]
            except GEOSException:
                pass
        # A failed optional subdivision must not take down the whole roof. Use the intact
        # parent graph which preceded the subdivision, in the original image coordinates.
        from . import valley_full_line_guard

        base = valley_full_line_guard.parent.field.parent.predict(image, roof, g)
        return {**base, "geometryFallback": "before valley subdivision"}
