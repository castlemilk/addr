"""Build support features from unlabelled first choices. Keep every abstention for scoring."""

import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from .. import roof_return_evidence as detector
from .blind_student_inputs import inputs
from .collect_contact_rows import load
from .contact_heights import ORIGINS, SOURCES
from .lower_section_neighbours import exclusions
from .measure_section_relief import relief_bank
from .reserve_lower_ends import CACHE, DEST, GROUPS, PREVIOUS, ROOT, WORK, digest, prev, read, write
from .section_rank_data import TESTS, bank
from .student_roof_data import CHIPS
from .train_lower_returns import raster

FOLDERS = {"new": PREVIOUS, "check": PREVIOUS / "check", **{g: DEST / g for g in GROUPS}}
DEV = ("fit", "validation")
PAST = (*TESTS, "fresh", "new", "check")


def records(g):
    if g in DEV:
        return load(g)[0], None
    cache = WORK if g in GROUPS else CACHE
    tag = g if g == "check" or g in GROUPS else g + "-photo"
    return read(cache / (tag + ".json"))["rows"], read(cache / (g + "-guarded.json"))


def jobs(g):
    rows, base = records(g)
    groups = defaultdict(list)
    photos = read(bank.WORK / (g + "-images.json"))["photos"] if g in TESTS else {}
    if g in DEV:
        heights = relief_bank(g)
    for i, r in enumerate(rows):
        if "position" not in r or r["clearance"] <= 1.25:
            continue
        if g in DEV:
            h = heights[r["position"]]
            # Include borderline negatives outside the old shortlist.
            if not (
                h[23] > 1.15 and h[1] > 0.2 and h[16] > 0.25 and h[37] > -0.25 and h[44] > 0.24
            ):
                continue
        else:
            a = base[i]
            if (
                a["action"] not in ("draw", "check", "prior draft", "retain")
                or a.get("source") != "measured"
            ):
                continue
            selected = a["pick"] or a["draft"]
            if (
                not selected
                or "part" not in selected
                or not np.allclose(np.asarray(selected["part"])[:4], r["ring"], rtol=0, atol=1e-5)
            ):
                continue
        uid = r["uid"]
        t = photos[uid]["tile"] if photos else r["tile"]
        groups[t].append((i, r))
    if g in FOLDERS:
        folder = FOLDERS[g]
        sites = {r["tile"]: r["site"] for r in read(folder / "sources.json")["tiles"]}
        src = read(folder / "surfaces.json")["tiles"]
        for t, entries, other, _ in inputs(folder):
            if t not in groups:
                continue
            hashes = {a["uid"]: a["sha"] for a in entries}
            yield (
                g,
                t,
                src[t],
                sites[t],
                [
                    (i, r, other[r["uid"]], CHIPS / (r["uid"] + ".png"), hashes[r["uid"]])
                    for i, r in groups[t]
                ],
            )
    else:
        src = read(SOURCES)["tiles"]
        if photos:
            near = exclusions(g)
        else:
            files = {t: s for t, s, *_ in prev.manifest(g)}
        for t, selected in groups.items():
            if not photos:
                items, near, _ = prev.inputs(t, files[t])
                hashes = {r["uid"]: r["sha"] for r in items}
            batch = []
            for i, r in selected:
                u = r["uid"]
                path = Path(photos[u]["path"]) if photos else prev.WORK / "chips" / (u + ".png")
                batch.append((i, r, near[u], path, None if photos else hashes[u]))
            yield g, t, src[t], None, batch


def tile(job):
    g, t, src, site, rows = job
    cv2.setNumThreads(1)
    if "path" not in src:
        return []
    h = raster(src)
    trees = dict(np.load(DEST / "returns.npz"))
    if site:
        mesh = dict(read(ROOT / site / (t + ".roofs.json")))
        loc = {}
        # Rebuild only the crop origin, matched to the source bytes by cloud().
        for uid in {r["uid"] for _, r, *_ in rows}:
            b = prev.large.surface(mesh[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
            loc[uid] = dict(fit=1, lo=np.floor(np.array(b.bounds[:2]) + [0, 8000] - 120))
    else:
        loc = read(ORIGINS / (t + ".json"))
    result = []
    for i, r, near, path, sha in rows:
        uid = r["uid"]
        if uid not in loc or loc[uid]["fit"] < 0.95:
            continue
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        if sha and hashlib.sha256(rgb.tobytes()).hexdigest() != sha:
            raise ValueError("Different photo")
        z = detector.evidence(
            from_wkt(r["p"]),
            r["edge"],
            r["ring"],
            rgb,
            r["g"],
            h,
            np.array(loc[uid]["lo"]) * r["g"],
            0.5,
            trees,
            near,
        )
        if z is not None:
            result.append(
                dict(
                    z,
                    index=i,
                    uid=uid,
                    tile=t,
                    path=str(path),
                    lo=np.array(loc[uid]["lo"]).tolist(),
                )
            )
    return result


def run(groups):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3) as pool:
        for name in groups:
            result = [z for batch in pool.map(tile, jobs(name)) for z in batch]
            print(name, len(result), flush=True)
            write(
                WORK / (name + "-fit.json"),
                dict(
                    rows=result,
                    code=digest(Path(detector.__file__)),
                    decoder=digest(DEST / "returns.npz"),
                    reader=digest(Path(__file__)),
                ),
            )


if __name__ == "__main__":
    import sys

    run(sys.argv[1:] or (*DEV, *PAST, *GROUPS))
