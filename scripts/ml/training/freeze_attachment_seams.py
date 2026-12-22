"""Record scores and alternatives without loading the reference answers."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
from shapely import Polygon, from_wkt

from . import calibrate_attachment_seams as cal
from . import choose_attachment_seams as select
from . import reserve_contact_check as contact
from .calibrate_attachment_seams import CACHE, OUT, detector, digest, prior, read, write
from .reserve_roof_seams import GROUPS, jobs

SETS = (*GROUPS, *prior.SETS)


@contextmanager
def registered(g):
    if g in GROUPS:
        with (
            patch.object(contact, "GROUPS", GROUPS),
            contact.allocation(g),
            prior.parent.register(),
        ):
            yield
    else:
        with prior.active(g):
            yield


def base(g):
    with registered(g):
        return prior.baseline(g)


def signature():
    policy = read(OUT / "policy.json")
    if (
        policy["versions"] != detector.versions()
        or policy["weights"] != digest(OUT / "seam.npz")
        or policy["code"] != digest(Path(select.__file__))
        or policy["calibration"] != digest(CACHE / "calibration.json")
    ):
        raise ValueError("Recalibrate before freezing")
    return dict(
        code=[digest(Path(p)) for p in (__file__, cal.__file__, prior.step.__file__)],
        prior=digest(prior.OUT / "sealed.json"),
        policy=digest(OUT / "policy.json"),
        allocations={g: digest(prior.DEST / g / "baseline.json") for g in GROUPS},
        old=digest(prior.OUT / "predictions.json"),
    )


def run(g):
    cv2.setNumThreads(1)
    cfg = read(OUT / "policy.json")
    old = base(g)
    saved = read(prior.OUT / (g + "-drawings.json")) if g in prior.SETS else None
    w = cal.models()
    draws = {}
    i = 0
    for job, (tile, entries, near, _) in zip(jobs(g), prior.inputs(prior.DEST / g), strict=True):
        if tile != job[1]:
            raise ValueError("Unaligned sheets")
        for entry, (b, args) in zip(entries, cal.cases(job, w), strict=True):
            uid = b["uid"]
            if uid != entry["uid"]:
                raise ValueError("Mismatched subjects")
            k = str(i)
            p = from_wkt(entry["p"])
            plans = cal.predict(p, near[uid], old[i], b, args)
            earlier = plans["baseline"]
            if saved is not None:
                prev = saved.get(k, {}).get("proposed")
                if bool(prev) != bool(earlier) or (
                    prev and not Polygon(prev["outline"]).equals(Polygon(earlier["outline"]))
                ):
                    raise ValueError(("Different preceding review", g, i, uid))
            final, reason = detector.resolve(**plans, rule=cfg["selected"]["policy"])
            broad, _ = detector.resolve(**plans, rule=cfg["broad"]["policy"])
            straight = None
            if final and final["source"] == "step":
                src = cv2.imread(str(prior.CHIPS / (uid + ".png")))[:, :, ::-1].copy()
                straight = prior.step.simpler(p, src, 0.125, b["bank"], final, near[uid])
            if old[i].get("pick") and any((earlier, final, broad)):
                raise ValueError("Attempt to replace automatic outline")
            if plans["options"] or any((earlier, final, broad)):
                draws[k] = dict(
                    uid=uid,
                    baseline=earlier,
                    proposed=final,
                    wide=broad,
                    straight=straight,
                    reason=reason,
                    rank=[r["index"] for r in plans["options"]],
                )
            i += 1
    if i != len(old):
        raise ValueError("Incomplete output")
    file = OUT / (g + "-drawings.json")
    write(file, draws)
    print(
        g,
        i,
        {
            t: sum(bool(x[t]) for x in draws.values())
            for t in ("baseline", "proposed", "wide", "straight")
        },
        flush=True,
    )
    return digest(file)


def verify_split():
    train = read(OUT / "fit.json")
    seen = set(train["roofs"]) | set(read(CACHE / "calibration.json")["buildings"])
    tiles = set(train["tiles"])
    photos = set()
    for g in SETS[::-1]:
        for t, items, _, _ in prior.inputs(prior.DEST / g):
            ids = {r["uid"] for r in items}
            pix = {r["sha"] for r in items}
            if g in GROUPS and (t in tiles or seen & ids or photos & pix):
                raise ValueError("Duplicate holdout")
            tiles.add(t)
            seen.update(ids)
            photos.update(pix)


def freeze():
    sig = signature()
    if (OUT / "locked.json").exists():
        if read(OUT / "locked.json")["source"] != sig:
            raise ValueError("Already scored")
        return
    verify_split()
    with ProcessPoolExecutor(3) as pool:
        results = dict(zip(SETS, pool.map(run, SETS), strict=True))
    local = read(prior.OUT / "predictions.json")
    write(OUT / "model.json", read(OUT / "policy.json"))
    write(OUT / "predictions.json", dict(local, base=sig["old"], model=digest(OUT / "model.json")))
    assert signature() == sig
    write(
        OUT / "locked.json",
        dict(source=sig, drawings=results, local=digest(OUT / "predictions.json")),
    )


if __name__ == "__main__":
    freeze()
