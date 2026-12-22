"""Reserve a separate contact challenge before testing a roof grouping proposal."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely import box, from_wkb
from shapely.affinity import translate

from .reserve_eave_routing import CACHE, OUT, bank, digest, history, read, save, verify

DATA = OUT / "confirmation"
TEMP = CACHE / "confirmation"
SITES = ("Altstaetten", "BadRagaz", "Buelach", "Lyss", "Thalwil", "Muri")


def select(sites):
    used = (
        history()
        + read(OUT / "allocation.json")["items"]
        + read(OUT / "challenge/allocation.json")["items"]
    )
    exclude = {r["tile"] for r in used}
    ids = {
        f.stem
        for folder in (bank.ROOT.parent / "photos", bank.ROOT.parent.parent / "chips")
        for f in folder.glob("*.png")
    }
    ids.update(r["uid"] for r in used)
    need = {True: 12, False: 4}
    extents = []
    candidates = sorted(
        item
        for s in sites
        for item in bank.eligible(s, ids)
        if item[1].stem not in exclude and item[4]
    )
    for seed, f, uid, p, _ in candidates:
        left, top, right, bottom = bank.crop_box(p)
        x, y = map(int, f.stem.split("-"))
        extent = translate(box(left, top, right, bottom), x * 10000, -(y + 1) * 10000)
        if any(extent.intersects(q) for q in extents):
            continue
        frame = np.array([-left, 10000 - top]) - 0.5
        near, _ = bank.mapped(
            f.with_suffix(".roofs.json"),
            {uid: (frame, np.array([right - left, bottom - top]), bank.G)},
        )
        peers = [from_wkb(w) for _, w in near[uid]]
        crop = translate(p, *frame)
        touching = any(crop.distance(q) * bank.G < 0.15 and q.area > p.area * 0.45 for q in peers)
        if not need[touching] or uid in ids:
            continue
        extents.append(extent)
        ids.add(uid)
        need[touching] -= 1
        yield seed, f, uid, p
        if not any(need.values()):
            break


def main():
    verify()
    DATA.mkdir(exist_ok=True)
    with patch.multiple(bank, OUT=DATA, CACHE=TEMP, TEST=SITES, choose=select):
        bank.reserve()
    rows = read(DATA / "allocation.json")["items"]
    prior = history() + read(OUT / "allocation.json")["items"]
    for field in ("tile", "sha", "uid"):
        if {a[field] for a in rows} & {b[field] for b in prior}:
            raise ValueError("Overlap " + field)
    save(
        DATA / "reservation.json",
        dict(
            size=len(rows),
            source=digest(Path(__file__)),
            allocation=digest(DATA / "allocation.json"),
        ),
    )


if __name__ == "__main__":
    main()
