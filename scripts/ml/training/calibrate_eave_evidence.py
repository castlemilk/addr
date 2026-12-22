"""Choose a review cutoff on disjoint validation roofs before opening visual marks."""

import hashlib
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from . import train_eave_evidence as training
from .reserve_eave_evidence import CACHE, OUT, audit, digest, read, save

model = training.model
MODES = ("colour", "combined")


def load():
    info = read(OUT / "fit.json")
    if (
        info["trainer"] != digest(Path(training.__file__))
        or info["allocation"] != digest(OUT / "allocation.json")
        or info["measurements"] != hashlib.sha256(training.model_source().encode()).hexdigest()
    ):
        raise ValueError("Different eave measurements")
    pack = {}
    for mode in MODES:
        f = OUT / (mode + ".npz")
        if info["results"][mode]["weight"] != digest(f):
            raise ValueError("Changed model")
        pack[mode] = dict(np.load(f, allow_pickle=False))
    return info, pack


def probes(j):
    cv2.setNumThreads(1)
    split = j[0]
    info, weights = load()
    use = {r["uid"] for r in info[split] if r["tile"] == j[1]}
    if not use:
        return []
    rows, origins, folder = training.locate(j)
    h = audit.frozen.data.raster(j[-1])
    out = []
    for a in rows:
        uid = a["uid"]
        if uid not in use:
            continue
        use.remove(uid)
        rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != a["sha"]:
            raise ValueError(uid)
        g = training.G
        z = training.wall.grid(rgb, g, h, np.asarray(origins[uid]) * g, 0.5)
        b = model.frame(from_wkt(a["p"]), g, rgb.shape)
        if split == "fit":
            out.append(model.width_change(b, z, g)[:2])
            continue
        for idx, dist in [(-1, 0), *itertools.product(range(4), (-1.0, 1.0))]:
            trial = b if idx < 0 else model.frame(model.slide(b, g, idx, dist), g, rgb.shape)
            if trial is None:
                continue
            a1 = model.strips(trial, rgb, g, z)
            profiles = [
                model.scores(a1[:, :, : info["results"][m]["width"]], weights[m]) for m in MODES
            ]
            out.append((idx, -dist, model.width_change(trial, z, g), profiles))
    if use:
        raise ValueError("Missing records")
    return out


def choose(sc, span, side, offset):
    signals = model.evidence(sc)
    clean = side < 0
    results = []
    for peak, gain, anchor in itertools.product(
        [0.48, 0.55, 0.62, 0.69], [0.16, 0.25, 0.34], [0.26, 0.36, 0.46]
    ):
        config = dict(peak=peak, gain=gain, anchor=anchor)
        choices = model.select(signals, span, config)[0]
        applied = choices.any(1)
        hit = (side == choices.argmax(1)) & applied
        err = abs(offset - (choices * signals[0]).sum(1))
        good = int((hit & (err <= 0.35)).sum())
        bad = int((applied & ~clean & (~hit | (err > 1.0))).sum())
        drift = int((applied & clean).sum())
        # Eight perturbations per unaltered roof. Penalise pristine drift and wrong-side changes.
        results.append(
            dict(
                score=good - 5 * bad - 16 * drift,
                good=good,
                wrong=bad,
                drift=drift,
                params=config,
            )
        )
    return max(results, key=lambda r: (r["score"], -r["drift"], -r["wrong"])), results


def calibrate():
    if (OUT / "locked.json").exists():
        raise ValueError("Already sealed")
    info, _ = load()
    with ProcessPoolExecutor(3) as pool:
        widths = [a for b in pool.map(probes, training.jobs("fit")) for a in b]
        bias = float(np.nanmedian(widths))
        print("typical width difference", bias, flush=True)
        rows = [a for b in pool.map(probes, training.jobs("validation")) for a in b]
    side, delta, span, profiles = map(np.asarray, zip(*rows, strict=True))
    np.savez_compressed(
        CACHE / "validation.npz", side=side, delta=delta, span=span, profiles=profiles
    )
    table = {}
    policy = dict(bias=bias)
    for i, mode in enumerate(MODES):
        use = span - bias if i else np.full_like(span, np.nan)
        best, all_options = choose(profiles[:, i], use, side, delta)
        print(mode, best, len(rows), "cases", flush=True)
        policy[mode] = best["params"]
        table[mode] = dict(best=best, trials=all_options)
    save(
        OUT / "operating.json",
        dict(
            policy=policy,
            validation=table,
            count=len(rows),
            untouched=int((side < 0).sum()),
            parent=digest(OUT / "fit.json"),
            source=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    calibrate()
