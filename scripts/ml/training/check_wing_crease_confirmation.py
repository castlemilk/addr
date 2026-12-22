"""Validate independently fitted, previously withheld wings on complete surveyed calibration roofs."""

import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon

from .. import wing_crease_confirmation as confirm
from .. import wing_junction_choice as model
from .. import wing_valley_spans as old
from . import calibrate_wing_junction_choice as cal
from .small_eave_returns import read, write
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import splits
from .train_wing_junction_choice import WORK
from .valley_span_metrics import measure


def case(job):
    r, row, pol = job
    file = cal.BANK / (r["id"] + ".npz")
    if not file.is_file():
        return None
    roof = Polygon(r["ring"], r["holes"])
    g = r["g"]
    base = r["graph"]
    capture = "single" if r["views"] == 1 else "multiple"
    with np.load(cal.prior.BANK / file.name) as z:
        inp = (roof, z["p"], z["ids"].tolist(), z["x"])
    with np.load(file) as z:
        p, x = z["p"], z["x"]
    legacy = old.draw(
        base, roof, g, r["entries"], r["prior"], old.registered()[0]["policy"][capture]
    )
    known = {b["id"] for b in base["lines"]}
    previous = [q for q in legacy["lines"] if q["id"] not in known and q["kind"] == "valley"]
    if not previous:
        return None
    reg = cal.prior.region(r["region"])
    forest = cal.regional("fusion-" + reg)
    align = cal.regional("alignment-" + reg)
    rank = (
        *model.junction_scores(x[: len(p)], forest, align),
        model.junction_scores(x[len(p) :], forest)[0] if len(p) < len(x) else [],
    )
    init, _ = model.selection(
        base,
        inp,
        g,
        (p, x[: len(p)], x[len(p) :]),
        forest,
        dict(**pol[capture], capture=capture),
        legacy=(legacy, r["prior"]),
        ranking=rank,
    )
    _, _, _, _, views = photographed(row)
    final = confirm.apply(init, base, previous, roof, g, views, True)

    def score(d):
        paths = [(np.array(q["points"]) * g).tolist() for q in d["lines"] if q["kind"] == "valley"]
        m = measure(r["valley"], paths)
        return len(m["matches"]), len(paths) - len(m["matches"]), m["coveredM"]

    before = np.array(score(init))
    after = np.array(score(final))
    return dict(
        id=r["id"], capture=capture, changed=final is not init, delta=(after - before).tolist()
    )


def main():
    card = read(WORK / "selected.json")
    rows = {r["id"]: r for r in splits()["calibration"]}
    jobs = [
        (
            r,
            {
                k: rows[r["id"]][k]
                for k in ("id", "image", "registeredPhoto", "eave", "metresPerPixel")
            },
            card["policy"],
        )
        for r in cal.rows()
    ]
    with ProcessPoolExecutor(6) as pool:
        r = [v for v in pool.map(case, jobs, chunksize=2) if v]
    total = np.sum([q["delta"] for q in r], axis=0)
    # Keep a prospective, limited-support lane separate when calibration supplies no
    # changed examples. It can be measured with the fully automatic held-out drawing.
    decision = bool(total[0] > 0 and total[0] >= total[1] and total[2] > 0)
    retention_trial = bool(total[1] <= 0 and total[0] >= 0 and total[2] >= 0)
    evidence = dict(
        eligibleRoofs=len(r),
        changed=sum(q["changed"] for q in r),
        delta=total.tolist(),
        evidenceForPromotion=decision,
        allowPriorRetentionTrial=retention_trial,
        assessment="Role head held out by region; the optical placement head was fitted on this calibration pool.",
    )
    card["confirmedCreases"] = evidence
    write(WORK / "selected.json", card)
    shutil.copyfile(WORK / "selected.json", model.MODEL.with_suffix(".json"))
    print(evidence, flush=True)


if __name__ == "__main__":
    main()
