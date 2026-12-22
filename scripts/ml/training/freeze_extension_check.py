"""Freeze the two seam decisions and every unresolved first choice together."""

import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
from shapely import Polygon, from_wkt

from .. import roof_attachment_consensus as model
from . import freeze_attachment_seams as first
from . import judge_attachment_seams as check_first
from .freeze_attachment_seams import cal, prior
from .reserve_contact_check import digest, read, write
from .reserve_extension_check import NAME, OUT, jobs, previous

SETS = (*first.SETS, NAME)


@contextmanager
def registered(g):
    if g == NAME:
        with (
            patch.object(previous, "GROUPS", (g,)),
            previous.allocation(g),
            previous.parent.register(),
        ):
            yield
    else:
        with first.registered(g):
            yield


def base(g):
    with registered(g):
        return prior.baseline(g)


def signature():
    return dict(
        versions=model.versions(),
        runner=digest(Path(__file__)),
        parent=digest(first.OUT / "locked.json"),
        sites=digest(OUT / "allocation.json"),
        policy=digest(first.OUT / "policy.json"),
    )


def lock():
    check_first.check()
    current = signature()
    if (OUT / "rule.json").exists():
        if read(OUT / "rule.json") != current:
            raise ValueError("Changed rule")
    else:
        write(OUT / "rule.json", current)


def verify():
    past = set(read(first.OUT / "fit.json")["roofs"]) | set(
        read(first.CACHE / "calibration.json")["buildings"]
    )
    tiles = set()
    photos = set()
    for group in SETS:
        for t, items, _, _ in prior.inputs(prior.DEST / group):
            ids = {r["uid"] for r in items}
            images = {r["sha"] for r in items}
            if group == NAME and (t in tiles or past & ids or photos & images):
                raise ValueError("Reused imagery")
            tiles.add(t)
            past.update(ids)
            photos.update(images)


def run(g):
    cv2.setNumThreads(1)
    previous = read(first.OUT / (g + "-drawings.json")) if g != NAME else None
    rule = read(first.OUT / "policy.json")["selected"]["policy"]
    batch = base(g)
    weights = cal.models()
    entries = {}
    i = 0
    for job, (tile, items, near, _) in zip(jobs(g), prior.inputs(prior.DEST / g), strict=True):
        assert tile == job[1]
        for item, (row, args) in zip(items, cal.cases(job, weights), strict=True):
            k = str(i)
            uid = row["uid"]
            if uid != item["uid"]:
                raise ValueError("Subject mismatch")
            p = from_wkt(item["p"])
            plans = cal.predict(p, near[uid], batch[i], row, args)
            before = plans["baseline"]
            trial, final, reason = model.variants(plans, rule)
            if previous is not None:
                for name, shape in (("baseline", before), ("proposed", trial)):
                    a = previous.get(k, {}).get(name)
                    if bool(a) != bool(shape) or (
                        a and not Polygon(a["outline"]).equals(Polygon(shape["outline"]))
                    ):
                        raise ValueError("Changed archived fit")
            straight = None
            if final and final["source"] == "step":
                photo = cv2.imread(str(prior.CHIPS / (uid + ".png")))[:, :, ::-1].copy()
                straight = prior.step.simpler(p, photo, 0.125, row["bank"], final, near[uid])
            opts = plans["options"]
            top = (
                opts[0] if opts and not final and not before and not batch[i].get("pick") else None
            )
            if any((before, final, trial, opts)):
                entries[k] = dict(
                    uid=uid,
                    baseline=before,
                    trial=trial,
                    proposed=final,
                    straight=straight,
                    reason=reason,
                    rank=[x["index"] for x in opts],
                    deferred=top,
                )
            i += 1
    if i != len(batch):
        raise ValueError("Different count")
    # Fixed review budget. This queue cannot change a scored outline.
    queue = sorted(
        (k for k, r in entries.items() if r["deferred"]),
        key=lambda k: -entries[k]["deferred"]["score"],
    )
    for n, k in enumerate(queue):
        if n >= round(0.01 * i):
            entries[k].pop("deferred")
        else:
            entries[k]["order"] = n + 1
    file = OUT / (g + "-drawings.json")
    write(file, entries)
    print(g, i, "recorded", flush=True)
    return digest(file)


def frozen(g):
    return digest(OUT / (g + "-drawings.json"))


if __name__ == "__main__":
    lock()
    if sys.argv[1:] == ["archive"]:
        with ProcessPoolExecutor(3) as pool:
            hashes = dict(zip(first.SETS, pool.map(run, first.SETS), strict=True))
        write(OUT / "archive.json", hashes)
    else:
        verify()
        hashes = read(OUT / "archive.json")
        if any(frozen(g) != hashes[g] for g in first.SETS):
            raise ValueError("Changed replay")
        if not (OUT / "locked.json").exists():
            hashes[NAME] = run(NAME)
            write(
                OUT / "locked.json",
                dict(
                    rule=signature(),
                    drawings=hashes,
                    inputs=digest(prior.DEST / NAME / "baseline.json"),
                ),
            )
