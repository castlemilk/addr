"""Test offset recovery on unchanged development photos with known eave perturbations."""

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from .. import roof_plane_registration as registration
from . import train_pitch_meetings as prior
from .plane_intersection_sources import OUT
from .validate_valley_geographies import write


def run():
    # Only roofs with a repeatable starting position support a known-distance check.
    # This tests sensitivity to an added displacement, not absolute map accuracy.
    _, dev = prior.groups()
    prior.initialise_runtime()
    errors = []
    trials = 0
    count = 0
    offsets = np.array([[0.3, -1.02], [-0.78, -0.36], [0.72, 0.48], [-0.36, 0.96]])
    for r in sorted(dev, key=lambda q: q["id"]):
        g = r["metresPerPixel"]
        roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
        photo = prior.image(r)
        audit = {}
        count += 1
        registration.locate(photo, roof, g, audit=audit)
        if (
            not audit
            or np.linalg.norm(audit["metres"]) > 0.11
            or audit["before"] < 0.48
            or audit["edges"] < 3
            or audit["independent"] < 1.5
        ):
            continue
        shift = offsets[trials % len(offsets)]
        moved = translate(roof, *(-shift / g))
        trials += 1
        fit = registration.locate(photo, moved, g)
        if fit:
            errors.append(float(np.linalg.norm(shift - fit["metres"])))
        if trials >= 120:
            break
    report = dict(
        examined=count,
        stable=trials,
        accepted=len(errors),
        abstained=trials - len(errors),
        offsetsM=offsets.tolist(),
        within25cm=sum(v <= 0.25 for v in errors),
        medianErrorM=round(float(np.median(errors)), 4) if errors else None,
        maxErrorM=round(max(errors), 4) if errors else None,
    )
    write(OUT / "offset-check.json", report)
    print(report)


if __name__ == "__main__":
    run()
