"""Lock the router, upstream forecasts, controls and local draws before the independent read."""

from pathlib import Path
from unittest.mock import patch

import cv2
from shapely import Polygon, union_all

from . import local_eave_routing as local
from . import reserve_eave_routing as reserve
from . import validate_eave_routing as dev
from .reserve_eave_routing import (
    CACHE,
    OUT,
    PRIOR,
    check,
    digest,
    history,
    old,
    read,
    save,
    verify,
)

LOCK = OUT / "locked.json"
INPUT = OUT / "predictions.json"
G = old.reserve.G
engine = dev.engine


def sources():
    with patch.multiple(old.base, OUT=OUT, CACHE=CACHE):
        yield from old.base.fresh()


def signature():
    meta = read(OUT / "reservation.json")
    if meta["source"] != digest(Path(reserve.__file__)) or meta["allocation"] != digest(
        OUT / "allocation.json"
    ):
        raise ValueError("Allocation changed")
    own = Path(__file__)
    val = OUT / ("validation-" + digest(Path(engine.__file__))[:12] + ".json")
    return dict(
        parent=PRIOR,
        validation=digest(val),
        reservation=digest(OUT / "reservation.json"),
        forecast=digest(INPUT),
        upstream=local.PIN,
        reader=digest(Path(".opencode/skills/addr-roof-model-loop/references/eave-reader.md")),
        code={
            f.name: digest(f)
            for f in [
                own,
                own.with_name("score_eave_routing.py"),
                *[Path(x.__file__) for x in (dev, engine, local, engine.photo, engine.eaves)],
            ]
        },
    )


def originals(pack, trained):
    for a, p, rgb, z, near in sources():
        modes = dev.trial(p, rgb, G, near, z, pack, trained, a["offset"])
        for key in ("route", "compact"):
            for field in ("proposal", "alternative"):
                if not (v := modes[key].get(field)):
                    continue
                shape = Polygon(v)
                if (
                    not shape.is_valid
                    or shape.difference(p).intersection(union_all(near)).area * G**2 > 0.01
                ):
                    raise ValueError("Unsafe move")
        yield dict(
            code=a["code"],
            sha=a["sha"],
            uid=a["uid"],
            site=a["site"],
            offset=a["offset"],
            p=list(p.exterior.coords),
            g=G,
            actions=modes,
        )


def archive(pack, trained):
    for a, p, rgb, z, near in old.sample.sources():
        modes = dev.trial(p, rgb, G, near, z, pack, trained, a["offset"])
        yield dict(
            code=a["code"],
            sha=a["sha"],
            uid=a["uid"],
            site=a["site"],
            p=list(p.exterior.coords),
            g=G,
            actions=modes,
        )
    # Same already declared simulation on the earlier path/roof controls and the lost repair.
    controls = [
        r
        for r in read(old.base.PRIOR / "visual-checks.json")
        if r["uid"][3:11] in ("423A921D", "6B72A286", "05F22041", "42EA298D")
    ]
    for a, rgb, z in old.parent.judge.old_pixels(controls):
        name = a["uid"][3:11]
        g = old.base.audit.G
        target = Polygon(a["points"])
        idx = 11 if name == "423A921D" else 0
        _, p = list(old.parent.judge.distort(target, g))[idx]
        modes = dev.trial(p, rgb, g, [], z, pack, trained)
        yield dict(
            code=name,
            sha=a["sha"],
            uid=a["uid"],
            site=a["tile"],
            p=list(p.exterior.coords),
            g=g,
            actions=modes,
        )


def generate():
    pack = old.base.weights()
    trained = old.training.load()
    return dict(
        fresh=list(originals(pack, trained)),
        archive=list(archive(pack, trained)),
        local=list(local.predict()),
    )


def main():
    cv2.setNumThreads(1)
    verify()
    check(read(OUT / "allocation.json")["items"], history())
    if LOCK.exists():
        if read(LOCK) != signature():
            raise ValueError("Unverified trial")
        if read(INPUT) != generate():
            raise ValueError("Prediction drift")
        print("Replay verified", digest(LOCK))
        return
    records = generate()
    save(INPUT, records)
    save(LOCK, signature())
    print("Frozen", {k: len(v) for k, v in records.items()}, digest(LOCK))


if __name__ == "__main__":
    main()
