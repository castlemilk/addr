"""Extract independent return and outer eave evidence without reading survey targets."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from .. import roof_oblique_eaves as ob
from .collect_return_profiles import DEV, GROUPS, PAST, jobs, raster, records
from .judge_return_drawings import check
from .reserve_oblique_roofs import CACHE, DEST, NAME, OUT, WORK, digest, include_wave, read, write
from .train_return_selector import bank

EVAL = (*PAST, *GROUPS, NAME)


def check_parent(g):
    if g in DEV:
        return
    if g != NAME:
        return check(g)
    b = read(OUT / "baseline.json")
    if (
        b["model"] != digest(DEST / "model.json")
        or b["plan"] != digest(OUT / "reserve.json")
        or b["source"] != digest(OUT / "surfaces.json")
        or any(
            b["data"][k] != digest(WORK / (g + suffix + ".json"))
            for k, suffix in (
                ("predictions", "-endpoints"),
                ("baseline", "-guarded"),
                ("evidence", "-fit"),
            )
        )
    ):
        raise ValueError("Changed blind inputs")


def previous(g):
    check_parent(g)
    rows, old = records(g)
    if g in DEV:
        return rows, None
    fitted = read(WORK / (g + "-endpoints.json"))
    return rows, [fitted.get(str(i), {}).get("fitted", a) for i, a in enumerate(old)]


def stamps(g):
    return dict(
        sampler=digest(Path(ob.__file__)),
        reader=digest(Path(__file__)),
        input=digest(WORK / (g + "-fit.json")),
    )


def collect(g):
    _, before = previous(g)
    fits = {r["index"]: r for r in bank(g)}
    choices = {}
    for _, t, src, _, batch in jobs(g):
        items = []
        for i, r, near, path, sha in batch:
            if i not in fits:
                continue
            f = fits[i]
            if f["uid"] != r["uid"] or f["tile"] != t:
                raise ValueError("Different registration")
            if before is None:
                item = f
            else:
                b = before[i]
                item = b["pick"] or b.get("separate") or b["draft"]
            if item and item.get("part"):
                items.append((i, r, near, path, sha, f, np.array(item["part"][:4])))
        if not items:
            continue
        surface = raster(src)
        for i, r, near, path, sha, f, q in items:
            rgb = cv2.imread(str(path))[:, :, ::-1].copy()
            if sha and hashlib.sha256(rgb.tobytes()).hexdigest() != sha:
                raise ValueError("Photo")
            x = ob.observe(
                from_wkt(r["p"]),
                r["edge"],
                q,
                rgb,
                r["g"],
                surface=surface,
                neighbours=near,
                origin=np.array(f["lo"]) * r["g"],
            )
            if x:
                choices[i] = dict(uid=r["uid"], choices=x)
    write(CACHE / (g + ".json"), dict(**stamps(g), data=choices))
    print(g, len(fits), len(choices), flush=True)


def choices(g):
    f = read(CACHE / (g + ".json"))
    if any(f[k] != v for k, v in stamps(g).items()):
        raise ValueError("Stale eave profiles")
    return {int(k): v for k, v in f["data"].items()}


if __name__ == "__main__":
    import sys

    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with include_wave():
        for group in sys.argv[1:] or (*DEV, *EVAL):
            collect(group)
