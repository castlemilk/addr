"""Learn the gain from drawing a complete gabled projection on separate survey roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_gable_channels as gables
from .. import roof_wing_channels as channels
from ..roof_wing_layout_model import valid
from . import fit_roof_wing_channels as initial
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays

OUT, WORK = initial.OUT, initial.WORK
WEIGHTS = channels.CARD.with_name("roof-wing-layouts-v48.npz")


def proposals(im, roof, g, base, surface):
    obs = channels.Evidence(im, roof, g, surface)
    opts = []
    for layout in gables.layouts(roof, g):
        trial = gables.drawing(roof, g, base, layout)
        if trial is not None and valid(trial, roof, g):
            opts.append((layout, gables.attributes(obs, layout, base), trial))
    return opts


def path(job):
    return WORK / "gable-data" / f"{job[0]}-{job[1]}-{job[2]}.json.gz"


def packet(job):
    original = {r["id"]: r for r in saved(initial.prep.fit.prev.fit.dev.path(job))["rows"]}
    tile = initial.prep.fit.prev.fit.roster.tile_surface(job[1])
    result = []
    for r in saved(initial.path(job))["rows"]:
        roof, g, _, height, _ = initial.prep.fit.context(original[r["id"]], tile)
        if not list(gables.wings(roof, g)):
            continue
        file = initial.prep.fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
        with Image.open(file) as im:
            row = dict(id=r["id"], split=r["split"])
            for mode, h in (("aerial", None), ("measured", height)):
                base = r[mode]["graph"]
                actual = initial.measure(r, base)
                options = []
                for layout, x, new in proposals(im, roof, g, base, h):
                    delta = initial.measure(r, new) - actual
                    options.append(dict(layout=layout.tolist(), x=x.tolist(), delta=delta.tolist()))
                row[mode] = options
            result.append(row)
    compressed(path(job), dict(tag=channels.DIGEST(gables.__file__), rows=result))
    print(job[0], job[1], job[2], len(result), flush=True)


def train():
    packets = [saved(path(j)) for j in initial.prep.fit.prev.fit.dev.batches()]
    if any(p["tag"] != channels.DIGEST(gables.__file__) for p in packets):
        raise ValueError("Different wing geometry")
    rows = [r for p in packets for r in p["rows"]]
    weights = {}
    for m in initial.MODES:
        tr = [r[m] for r in rows if r["split"] != "calibration" and r[m]]
        x = np.array([q["x"] for opts in tr for q in opts])
        y = np.array([q["delta"] for opts in tr for q in opts])
        s = np.array([1.0, 1.0, 0.14, 0.65])
        target = (y * s).reshape(-1, 12)
        forest = ExtraTreesRegressor(
            n_estimators=128,
            min_samples_leaf=4,
            max_depth=12,
            max_features=0.78,
            random_state=4817,
            n_jobs=2,
        )
        forest.fit(x, target, sample_weight=[1.0 / np.sqrt(len(v)) for v in tr for _ in v])
        head = initial.prep.arrays(forest)
        np.testing.assert_allclose(
            channels.previous.estimates(x[::11], head), forest.predict(x[::11]), atol=1e-8
        )
        weights.update({m + "_" + k: v for k, v in head.items()})
        print(m, len(tr), len(x), "potential gains", int((y[:, :, 0].sum(1) > 0).sum()), flush=True)
    save_arrays(WEIGHTS, **weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=initial.prep.fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, initial.prep.fit.prev.fit.dev.batches()))
    else:
        train()
