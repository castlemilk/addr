"""Choose admission and endpoint cutoffs on independent full drawings before opening the test roofs."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import colour_edge_junctions as model
from .. import wing_junction_choice as previous
from .. import wing_valley_spans as wings
from . import calibrate_wing_junction_choice as cal
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, read
from .terrace_rim_learning import photographed
from .train_colour_edge_junctions import WORK, targets
from .train_intersecting_pitches import splits


@cache
def weights():
    file = model.MODEL.with_suffix(".npz")
    if digest(file) != read(WORK / "fit.json")["weights"]:
        raise ValueError("Trained weights have changed")
    with np.load(file) as f:
        return dict(f)


def extract(job):
    r, row = job
    cv2.setNumThreads(1)
    file = cal.BANK / (r["id"] + ".npz")
    if not file.exists():
        return None
    roof, g, _, _, views = photographed(row)
    outline = Polygon(r["ring"], r["holes"])
    graph = r["graph"]
    capture = "single" if len(views) == 1 else "multiple"
    setting = wings.registered()[0]
    legacy = wings.draw(
        graph, outline, g, r["entries"], r["prior"], setting["policy"][capture], setting["weights"]
    )
    with np.load(cal.prior.BANK / file.name) as z:
        inp = (outline, z["p"], z["ids"].tolist(), z["x"])
    with np.load(file) as z:
        p, x = z["p"], z["x"]
    obs = (p, x[: len(p)], x[len(p) :])
    reg = cal.prior.region(r["region"])
    forest = cal.regional("fusion-" + reg)
    ranking = (
        *previous.junction_scores(obs[1], forest, cal.regional("alignment-" + reg)),
        previous.junction_scores(obs[2], forest)[0] if len(obs[2]) else [],
    )
    old, _, paths = model.earlier(graph, inp, g, views, obs, (legacy, r["prior"]), ranking)
    offers = model.proposals(graph, old, legacy, paths, outline, g, views, weights())
    return dict(id=r["id"], capture=capture, region=reg, plan=offers, old=old, g=g)


def collect():
    roster = splits()
    originals = {r["id"]: r for r in roster["calibration"]}
    jobs = [
        (
            r,
            {
                k: originals[r["id"]][k]
                for k in ("id", "eave", "registeredPhoto", "image", "metresPerPixel")
            },
        )
        for r in cal.rows()
    ]
    with ProcessPoolExecutor(7) as pool, gzip.open(WORK / "development.jsonl.gz", "wt") as f:
        for i, r in enumerate(pool.map(extract, jobs, chunksize=2), 1):
            if r is not None:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 100 == 0:
                print("Development roofs", i, flush=True)


def fit_roles():
    from sklearn.ensemble import ExtraTreesRegressor

    rows = {r["id"]: r for r in cal.rows()}
    xs, ys, ws, regions = [], [], [], []
    with gzip.open(WORK / "development.jsonl.gz", "rt") as f:
        for item in map(json.loads, f):
            r = rows[item["id"]]
            fits = [a for group in item["plan"]["offers"] for a in group["fits"]]
            if not fits:
                continue
            q = np.array([a["path"] for a in fits])
            truth = np.asarray(r["valley"] + r["shortValley"]).reshape(-1, 2, 2)
            vals = targets(q, truth)
            ctx = model.role_context(r["graph"])
            xs.append(
                np.asarray(
                    [
                        model.role_row(a, group, ctx)
                        for group in item["plan"]["offers"]
                        for a in group["fits"]
                    ]
                )
            )
            ys.append(vals[:, [1, 5, 4]])
            ws.append(np.where(vals[:, 1] > 0, 1.8, 1.0) / max(1.0, len(q) / 15) ** 0.5)
            regions.extend([item["region"]] * len(q))
    x, y, w, reg = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), np.array(regions)
    for region in [*sorted(set(reg)), "release"]:
        use = reg != region
        forest = ExtraTreesRegressor(
            n_estimators=80,
            max_depth=8,
            min_samples_leaf=6,
            max_features=0.82,
            n_jobs=6,
            random_state=9583,
        )
        forest.fit(x[use], y[use], sample_weight=w[use])
        head = arrays(forest)
        np.savez_compressed(WORK / ("role-" + region + ".npz"), **head)
    import shutil

    shutil.copyfile(WORK / "role-release.npz", model.MODEL.with_name(model.VERSION + "-role.npz"))
    print("Regional role training", len(x), int(y[:, 0].sum()), sorted(set(reg)), flush=True)


@cache
def held_region(region):
    with np.load(WORK / ("role-" + region + ".npz")) as f:
        return dict(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["collect", "roles", "both"], default="both", nargs="?")
    stage = p.parse_args().stage
    if stage in ("collect", "both"):
        collect()
    if stage in ("roles", "both"):
        fit_roles()
