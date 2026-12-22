"""Gate a physically measured roof partition on an independently learned photographic seam."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_terrace_platforms as platforms
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..roof_local_terraces import select
from ..roof_terrace_evidence import RoofImage
from . import terrace_samples as data
from .fit_local_terraces import roster
from .local_terrace_trial import WORK
from .small_eave_returns import shell, write


def job(item):
    split, folder, r = item
    cv2.setNumThreads(1)
    with np.load(WORK / "platforms" / split / (r["id"] + ".npz")) as a:
        if not len(a["x"]):
            return
        use = platforms.two_levels(a["x"])
        if not use.any():
            return
        p = a["p"][use]
        ref = a["ref"]
        family = str(a["family"])
    im, peers = data.bank.aerial.photographs(folder, r)
    roof = shell(r)
    g = r["g"]
    v = platforms.seam_agreement([RoofImage(img, roof, g) for img in [im, *peers]], p / g)
    return p, ref, v, family


def evaluate(rows, cut):
    matched = false = sites = pitched_false = 0
    for p, ref, v, family in rows:
        ii = select(p, np.zeros(len(p), int), v, np.ones(len(p)), [cut], 1)
        n = len(line_match_pairs(ref.tolist(), p[ii].tolist()))
        matched += n
        false += len(ii) - n
        sites += n > 0
        pitched_false += len(ii) - n if family == "pitched" else 0
    return dict(
        cut=round(float(cut), 3),
        matched=matched,
        false=false,
        roofs=sites,
        pitchedFalse=pitched_false,
    )


def run():
    out = {}
    for stage in ("train", "validation"):
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = [v for v in pool.map(job, roster(stage), chunksize=8) if v is not None]
        out[stage] = [evaluate(rows, cut) for cut in np.arange(0.30, 0.976, 0.025)]
    # Calibrate only predeclared physical gates and require repeat support in training and validation.
    intervals = [
        v
        for t, v in zip(out["train"], out["validation"], strict=True)
        if min(t["roofs"], v["roofs"]) >= 5
        and t["matched"] >= 3 * t["false"]
        and v["matched"] >= 5 * v["false"]
        and v["pitchedFalse"] <= 1
    ]
    out["selected"] = (
        max(intervals, key=lambda v: (v["matched"] - v["false"], -v["false"], v["cut"]))
        if intervals
        else None
    )
    write(WORK / "agreement.json", out)
    print(
        out["selected"],
        [(v["cut"], v["matched"], v["false"]) for v in out["validation"][::3]],
        flush=True,
    )


if __name__ == "__main__":
    run()
