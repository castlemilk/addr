"""Account for individual false lines in the frozen 84-roof Thun comparison."""

from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from ..experiments.roof_benchmark.reviews import line_match_pairs
from .small_eave_returns import digest, read, write
from .stepped_roof_samples import REPORT as EARLIER
from .stepped_roof_samples import WORK as ARCHIVE
from .swiss_valley_labels import classify, roof_heights

REPORT = Path("docs/mooroolbark-residential/raised-step-valleys")
WORK = Path(".run/roof-drainage-v3")


def profile(line, triangles):
    """Count actual inward slopes and discontinuities at nine stations on this drawing."""
    a, b = line[0], line[-1]
    unit = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    normal = unit[::-1] * [-1, 1]
    center = a + np.linspace(0.10, 0.90, 9)[:, None] * (b - a)
    offsets = np.array([-1.0, -0.65, -0.40, -0.20, 0, 0.20, 0.40, 0.65, 1.0])
    z, gradient = roof_heights(center[:, None] + normal * offsets[None, :, None], triangles)
    ok = np.isfinite(z).all(axis=1)
    if not ok.any():
        return dict(type="unresolved", stations=0)
    z = z[ok]
    slope = (gradient[ok] * normal).sum(axis=-1)
    jump = np.abs(np.diff(z, axis=1) - np.diff(offsets) * (slope[:, 1:] + slope[:, :-1]) * 0.5).max(
        axis=1
    )
    labels = classify(np.array([[a, b]]), triangles)
    kind = {
        -1: "mixed or unresolved",
        0: "continuous other",
        1: "draining planes",
        2: "height step",
    }[int(labels[0])]
    return dict(
        type=kind,
        stations=int(ok.sum()),
        jumpStations=int((jump > 0.42).sum()),
        medianJumpM=round(float(np.median(jump)), 3),
        convergentStations=int(
            ((slope[:, 0] < -0.08) & (slope[:, -1] > 0.08) & (jump < 0.15)).sum()
        ),
        medianCrossSlopes=np.median(slope[:, [0, -1]], axis=0).round(3).tolist(),
    )


def run():
    name = "confirmation"
    directory = ARCHIVE / name
    labels = read(directory / "answers.json")
    inputs = read(directory / "inputs.json")
    triangles = dict(read(ARCHIVE / "confirm-source/2613-1178.roofs.json"))
    seals = {k: read(EARLIER / (name + "-" + k + "-seal.json")) for k in ("before", "after")}
    checks = []
    for row in inputs:
        uid, g = row["id"], row["g"]
        answer = labels[uid]
        reference = (np.array(answer["valleys"]) * g).tolist()
        false = {}
        for gen in ("before", "after"):
            path = directory / "predictions" / (uid + "-" + gen + ".json")
            assert digest(path) == seals[gen]["drawings"][uid]
            paths = [(np.asarray(v) * 2 * g).tolist() for v in read(path)["valleys"]]
            hits = {j for _, j in line_match_pairs(reference, paths)}
            false[gen] = [(j, xy) for j, xy in enumerate(paths) if j not in hits]
        if not any(false.values()):
            continue
        old, new = ([q[1] for q in false[k]] for k in ("before", "after"))
        pairs = line_match_pairs(old, new)
        ai, bi = {i for i, _ in pairs}, {j for _, j in pairs}
        tri = np.array(triangles[uid])

        def world(pts, tri=tri, answer=answer, g=g):
            minx = tri[:, :, 0].min()
            maxy = tri[:, :, 1].max()
            start = np.asarray(answer["ring"]).min(axis=0) * g
            return (np.asarray(pts) - start) * [1, -1] + [minx, maxy]

        for gen, keep in (("after", bi), ("before", ai)):
            for k, (index, path) in enumerate(false[gen]):
                if gen == "before" and k in keep:
                    continue
                state = ("retained" if k in keep else "introduced") if gen == "after" else "removed"
                p = LineString(path)
                near = max(
                    (
                        p.intersection(LineString(q).buffer(0.50, cap_style="flat")).length
                        / p.length
                        for q in reference
                    ),
                    default=0.0,
                )
                checks.append(
                    dict(
                        building=uid,
                        source=gen,
                        lineIndex=index,
                        change=state,
                        pathMetres=path,
                        lengthM=round(p.length, 2),
                        nearValleyFraction=round(near, 3),
                        **profile(world(path), tri),
                    )
                )
    write(REPORT / "84-line-audit.json", checks)
    from collections import Counter

    print(Counter(c["change"] for c in checks))
    for c in checks:
        if c["change"] == "introduced":
            print(
                c["building"][:11],
                c["lineIndex"],
                c["type"],
                c["jumpStations"] if c["stations"] else "-",
                c["nearValleyFraction"],
            )
    return checks


if __name__ == "__main__":
    run()
