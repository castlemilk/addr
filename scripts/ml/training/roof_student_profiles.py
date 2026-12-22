"""Post-score visual audit of actual height samples. No model reads this file."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import map_coordinates

from .confirm_roof_student import records
from .contact_heights import ORIGINS, SOURCES
from .review_roof_student import CHECK, ROOT, verify_extra
from .student_photo_inputs import TESTS
from .student_roof_data import DEST, WORK, G, digest, prev, read


def sample(ring, lo, h):
    a, b, c, d = (np.asarray(ring) + lo + 0.5) * G
    v = b - a
    depth = np.linalg.norm(v)
    # 21 transects across the central 80% of the proposed span. Reference to the
    # median of the central strip, because the terrain may slope or include trees.
    dist = np.linspace(-2.5, depth + 2.5, 81)
    pts = a + (d - a) * np.linspace(0.1, 0.9, 21)[:, None, None] + dist[None, :, None] * v / depth
    z = map_coordinates(h, (pts / 0.5 - 0.5).transpose(2, 0, 1)[::-1], order=1, cval=np.nan)
    if not np.isfinite(z).all() or np.ptp(z) > 100:
        return None
    main = np.median(z[:, dist < -0.75])
    lower = np.median(z[:, (dist >= depth * 0.2) & (dist <= depth * 0.8)])
    outer = np.median(z[:, dist >= depth + 1.0])
    y = np.percentile(z - lower, [25, 50, 75], axis=0)
    return dict(
        curves=y.round(2).tolist(),
        depth=round(float(depth), 2),
        step=round(float(main - lower), 2),
        drop=round(float(lower - outer), 2),
    )


def render():
    verify_extra()
    cards = json.loads((DEST / "review.js").read_text().split(" = ", 1)[1].strip().rstrip(";"))
    ids = {r["id"] for r in cards}
    selected = defaultdict(dict)
    for s in read(WORK / "all.json"):
        if s["id"] in ids:
            selected[s["group"]][s["index"]] = s["id"]
    out = {}
    for g, index in selected.items():
        config = {"new": DEST, "check": CHECK}.get(g)
        src = read(config / "surfaces.json" if config else SOURCES)["tiles"]
        if config:
            sites = {t["tile"]: t["site"] for t in read(config / "sources.json")["tiles"]}
        photos = read(prev.bank.WORK / (g + "-images.json"))["photos"] if g in TESTS else None
        data = records(g)[0]
        by = defaultdict(list)
        for i, k in index.items():
            r = data[i]
            if r["ring"]:
                by[photos[r["uid"]]["tile"] if photos else r["tile"]].append((k, r))
        for t, items in by.items():
            if "path" not in src[t]:
                continue
            if config:
                mesh = dict(read(ROOT / sites[t] / (t + ".roofs.json")))
            else:
                loc = read(ORIGINS / (t + ".json"))
            f = Path(src[t]["path"])
            if digest(f) != src[t]["sha256"]:
                raise ValueError("Different laser grid")
            with rasterio.open(f) as grid:
                h = grid.read(1, masked=True).astype("f4").filled(np.nan)
            for k, r in items:
                uid = r["uid"]
                if config:
                    first = prev.large.surface(mesh[uid], np.zeros(2), G)[0][2].simplify(0.96)
                    lo = np.floor(np.array(first.bounds[:2]) + [0, 8000] - 120)
                else:
                    if loc[uid]["fit"] < 0.95:
                        continue
                    lo = np.array(loc[uid]["lo"])
                q = sample(r["ring"], lo, h)
                if q:
                    out[k] = dict(q, tile=t)
    (DEST / "profiles.js").write_text(
        "const profiles = " + json.dumps(out, separators=(",", ":")) + ";\n"
    )
    print("profiles", len(out))


if __name__ == "__main__":
    render()
