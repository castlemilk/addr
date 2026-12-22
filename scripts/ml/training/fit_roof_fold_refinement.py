"""Learn native fold alignment, upper eaves and seam roles on separate surveyed buildings."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from shapely import affinity
from shapely.geometry.polygon import orient
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from .. import roof_fold_evidence as ev
from .. import roof_junction_completion as baseline
from ..scene_training import atomic_json
from . import fit_roof_junction_completion as prev
from . import roof_fold_refinement_roster as roster
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching

OUT, WORK = roster.OUT, roster.WORK
MODES = ("aerial", "measured")
VERSION = "roof-fold-refinement-v46"
WEIGHTS = baseline.CARD.with_name(VERSION + ".npz")


def context(r, tile):
    view = prev.fit.development_view(r, tile)
    if view is None:
        return None
    _, roof, origin = view
    g = r["g"]
    grid, tie, cell, source = prev.fit.roster.surface(
        tile, r["id"], affinity.translate(roof, *origin), g
    )
    heights = (grid, np.asarray(tie) - origin, cell, source)
    ref = {k: np.asarray(r["ref"][k]).reshape(-1, 2, 2) - origin for k in ev.KINDS}
    return roof, g, origin, heights, ref


def fold_examples(ref, rng, g):
    samples = []
    labels = []
    for k, kind in enumerate(ev.KINDS):
        eligible = [p for p in ref[kind] if np.linalg.norm(p[1] - p[0]) * g >= 0.38]
        for index in rng.permutation(len(eligible))[:12]:
            p = eligible[index]
            u = p[1] - p[0]
            u /= np.linalg.norm(u)
            n = u[::-1] * [-1, 1]
            # Include same-orientation shifts and lines with just one bad endpoint.
            for shift in [
                (0, 0),
                (0.10, -0.06),
                (-0.10, 0.1),
                (0.22, 0.22),
                (-0.40, -0.40),
                (0.70, 0.70),
                (1.25, 1.25),
                (0, 0.85),
                (0, -1.35),
                (-1.05, 0.62),
            ]:
                offsets = np.array(shift) * rng.choice([-1.0, 1.0])
                q = p + offsets[:, None] * n / g
                actual = np.linspace(offsets[0], offsets[1], 11)
                y = float(np.exp(-((actual / 0.34) ** 2)).mean())
                samples.append(q)
                labels.append([*(np.eye(3)[k] * y), y])
    return np.array(samples).reshape(-1, 2, 2), labels


def eave_examples(obs, roof, g, rng):
    ring = np.asarray(
        orient(roof, sign=1).simplify(0.12 / g, preserve_topology=True).exterior.coords[:-1]
    )
    rows = []
    ys = []
    for i in rng.permutation(len(ring))[:12]:
        p = ring[[i, (i + 1) % len(ring)]]
        delta = p[1] - p[0]
        if not 1.4 <= np.linalg.norm(delta) * g <= 24:
            continue
        n = delta[::-1] * [-1, 1] / np.linalg.norm(delta)
        shifts = np.array([0, 0.09, -0.09, 0.29, -0.32, 0.62, -0.65, 0.99, -1.1, 1.65, -1.6])
        rows.extend(obs.eave_features(p + shifts[:, None, None] * n / g, n))
        ys.extend(np.exp(-((shifts / 0.31) ** 2))[:, None])
    return rows, ys


def features(job):
    a, t, i, _ = job
    tile = prev.fit.roster.tile_surface(t)
    folder = WORK / "development"
    folder.mkdir(parents=True, exist_ok=True)
    matrices = {}
    cases = []

    def append(name, x, y):
        if len(y):
            matrices.setdefault(name, []).append(np.column_stack([x, y]).astype("f4"))

    for r in saved(prev.fit.dev.path(job))["rows"]:
        g = r["g"]
        item = dict(id=r["id"], split="calibration" if a == "calibration" else "train")
        cases.append(item)
        scene = context(r, tile)
        if scene is None:
            continue
        roof, g, origin, terrain, ref = scene
        item["g"] = g
        item["ref"] = {k: v.tolist() for k, v in ref.items()}
        item["ring"] = np.asarray(roof.exterior.coords[:-1]).tolist()
        item["holes"] = [np.asarray(h.coords[:-1]).tolist() for h in roof.interiors]
        earlier = prev.relocate(r["base"], origin)
        straight = {**prev.relocate(r["current"], origin), "jointLayout": r["layout"]}
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(r["id"].encode()).digest()[:6], "big")
        )
        im = Image.open(prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png"))
        p, y = fold_examples(ref, rng, g)
        field = baseline.parent.parent.plane.field_model.infer(im, roof, g)
        for mode, src in zip(MODES, (None, terrain), strict=True):
            obs = ev.Evidence(im, roof, g, src)
            if mode == "measured" and obs.profile.height is None:
                continue
            if len(y):
                append("fold" + mode, obs.matrix(p), y)
            if mode == "aerial":
                x, ey = eave_examples(obs, roof, g, rng)
                append("eave", x, ey)
            gr = baseline.complete(im, roof, g, field, straight, earlier, src)
            opts = ev.spans(gr, g)
            item[mode] = {k: gr[k] for k in ("roofFaces", "lines", "apexes")}
            if opts:
                ps = np.array([q[0] for q in opts])
                fy = np.array([matching(ref[k] * g, ps * g).any(0) for k in ev.KINDS]).T.astype(
                    float
                )
                append("role" + mode, ev.edge_context(obs, gr, opts), fy)
        im.close()
    key = f"{a}-{t}-{i}"
    np.savez_compressed(
        folder / (key + ".npz"), **{k: np.concatenate(v) for k, v in matrices.items()}
    )
    compressed(folder / (key + ".json.gz"), cases)
    print(key, len(cases), flush=True)


def fit():
    folder = WORK / "development"
    train = set()
    cal = set()
    data = {}
    for a, t, i, _ in prev.fit.dev.batches():
        name = f"{a}-{t}-{i}"
        cases = saved(folder / (name + ".json.gz"))
        dst = cal if a == "calibration" else train
        ids = {r["id"] for r in cases}
        if len(ids) != len(cases) or ids & dst:
            raise ValueError("Repeated training roof")
        dst.update(ids)
        if a != "calibration":
            with np.load(folder / (name + ".npz")) as pack:
                for k in pack:
                    data.setdefault(k, []).append(pack[k])
    test = {r["id"] for r in saved(roster.previous.OUT / "drawings.json.gz")}
    for cfg in roster.PANELS.values():
        test.update(
            r["id"] for group in saved(cfg.out / "footprints.json.gz").values() for r in group
        )
    if train & cal or (train | cal) & test:
        raise ValueError("Train/calibration/test leak")
    weights = {}
    samples = {}
    for name, pieces in data.items():
        mat = np.concatenate(pieces)
        nout = 1 if name == "eave" else 3 if name.startswith("role") else 4
        x, y = mat[:, :-nout], mat[:, -nout:]
        mean = x.mean(0, dtype="f8")
        std = x.std(0, dtype="f8").clip(0.012)
        z = np.clip((x - mean) / std, -6, 6)
        fit = MLPRegressor(
            hidden_layer_sizes=(28,),
            activation="tanh",
            alpha=0.07,
            early_stopping=True,
            validation_fraction=0.12,
            max_iter=110,
            random_state=465,
            learning_rate_init=0.002,
            batch_size=min(160, len(x)),
        )
        with threadpool_limits(1):
            fit.fit(z, y[:, 0] if nout == 1 else y)
        params = dict(
            mean=mean,
            scale=std,
            linear=fit.coefs_[0],
            bias=fit.intercepts_[0],
            out=fit.coefs_[1],
            offset=fit.intercepts_[1],
        )
        weights.update({name + "_" + k: v for k, v in params.items()})
        samples[name] = dict(examples=len(y), outputs=nout)
        print(name, samples[name], flush=True)
    save_arrays(WEIGHTS, **weights)
    atomic_json(
        OUT / "training.json",
        dict(trainingIds=sorted(train), calibrationIds=sorted(cal), heads=samples),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=prev.fit.roster.init) as pool:
            list(pool.map(features, prev.fit.dev.batches()))
    else:
        fit()
