"""Choose shift and role thresholds on calibration roofs; keep physical roof IDs out of the model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from shapely.geometry.polygon import orient

from .. import roof_fold_refinement as model
from ..scene_training import atomic_json
from . import fit_roof_fold_refinement as fit
from . import roof_fold_refinement_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
JUNCTION = (0.018, 0.036, 0.06, 0.10, 0.16, 0.25, 0.40, 2.0)
EAVE = (0.14, 0.26, 0.40, 0.58, 0.76, 2.0)
ADD = (0.36, 0.48, 0.60, 0.72, 0.84, 0.94, 2.0)
CHANGE = (0.36, 0.48, 0.60, 0.72, 0.84, 0.94, 2.0)
MARGIN = (0.12, 0.24, 0.38)
compact = roster.previous.old.compact


def metrics(graph, ref, g):
    r = roster.previous.measure({**ref, "apex": None}, graph, g, True)
    return np.array(
        [sum(x[k] for x in r.values()) for k in ("matched", "false", "coveredM", "full")]
    )


def image_eaves(obs, g, rng, head):
    # Pair an exact surveyed eave with the same aerial and a displaced footprint.
    # Evaluate registration under normal projection uncertainty independently of the scene edits.
    ring = np.asarray(
        orient(obs.roof, sign=1).simplify(0.12 / g, preserve_topology=True).exterior.coords[:-1]
    )
    result = []
    for i in rng.permutation(len(ring))[:5]:
        p = ring[[i, (i + 1) % len(ring)]]
        v = p[1] - p[0]
        w = np.linalg.norm(v) * g
        if not 1.25 <= w <= 14:
            continue
        n = v[::-1] * [-1, 1] / np.linalg.norm(v)
        for shift in (0.0, 0.82, 1.22):
            depths = np.r_[0.0, np.arange(0.32, 1.66, 0.10)]
            x = obs.eave_features(p + (depths - shift)[:, None, None] * n / g, n)
            proposed = model.geometry.eave_peak(x, depths, head)
            if proposed is None:
                continue
            k, gain = proposed
            result.append([gain, shift, abs(depths[k] - shift)])
    return result


def packet(job):
    a, t, i, _ = job
    inputs = saved(WORK / "development" / f"{a}-{t}-{i}.json.gz")
    original = {r["id"]: r for r in saved(fit.prev.fit.dev.path(job))["rows"]}
    tile = fit.prev.fit.roster.tile_surface(t)
    weights = model.load_heads(model.DIGEST(model.WEIGHTS))
    output = []
    for r in inputs:
        if "aerial" not in r:
            continue
        rr = original[r["id"]]
        roof, g, _, surface, ref = fit.context(rr, tile)
        rng = np.random.default_rng(int.from_bytes(r["id"].encode()[:6], "big"))
        with Image.open(fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")) as image:
            for mode, src in zip(fit.MODES, (None, surface), strict=True):
                if mode not in r:
                    continue
                base = r[mode]
                obs, m, heads = model.inputs(image, roof, g, src, weights)
                if m != mode:
                    raise ValueError("Missing calibration heights")
                interior = model.geometry.interior_moves(obs, base, heads["fold"])
                eaves = model.geometry.eave_moves(obs, base, heads["eave"])
                counts = metrics(base, ref, g)
                variants = {}
                links = {}
                for j, e in product(JUNCTION, EAVE):
                    sel = (
                        tuple(h for h, (s, _) in enumerate(interior) if s >= j),
                        tuple(h for h, (s, *_) in enumerate(eaves) if s >= e),
                    )
                    key = str(sel)
                    links[str((j, e))] = key
                    if key in variants:
                        continue
                    gr, n, upper = model.geometry.align(
                        base, obs, heads, dict(junction=j, eave=e), proposals=(interior, eaves)
                    )
                    offers = model.role_offers(obs, gr, heads["role"])
                    variants[key] = dict(
                        graph=compact(gr),
                        offers=offers,
                        counts=metrics(gr, ref, g).tolist(),
                        nodes=n,
                        eaves=upper,
                    )
                output.append(
                    dict(
                        id=r["id"],
                        mode=mode,
                        g=g,
                        ref={k: v.tolist() for k, v in ref.items()},
                        base=counts.tolist(),
                        variants=variants,
                        links=links,
                        synthetic=image_eaves(obs, g, rng, heads["eave"])
                        if mode == "aerial"
                        else [],
                    )
                )
    compressed(WORK / f"cal-{t}-{i}.json.gz", output)
    print(t, i, len(output), flush=True)


def objective(delta):
    hits, fp, length, full = delta
    return 2 * hits - 1.7 * fp + 0.23 * length + 0.28 * full


def calibrate():
    cases = [r for p in sorted(WORK.glob("cal-*.json.gz")) for r in saved(p)]
    rules = {}
    book = {}
    for mode in fit.MODES:
        rows = [r for r in cases if r["mode"] == mode]
        if len(rows) != len(set(r["id"] for r in rows)) or not rows:
            raise ValueError("Bad calibration roster")
        synth = [v for r in cases if r["mode"] == "aerial" for v in r["synthetic"]]
        opt = None
        for j, e in product(JUNCTION, EAVE):
            vs = [r["variants"][r["links"][str((j, e))]] for r in rows]
            delta = sum(
                (np.subtract(v["counts"], r["base"]) for r, v in zip(rows, vs, strict=True)),
                np.zeros(4),
            )
            good = sum(shift - new > 0.34 for gain, shift, new in synth if gain >= e)
            bad = sum(new - shift > 0.34 for gain, shift, new in synth if gain >= e)
            # Calibrate the inset on independently shifted survey perimeters as well as untouched ones.
            safety = delta[0] >= 0 and delta[1] <= max(0, delta[0]) and delta[2] >= -0.01
            key = (safety, objective(delta) + 0.022 * (good - 2.7 * bad), j, e)
            if opt is None or key > opt[0]:
                opt = key, j, e, delta, [good, bad]
        _, j, e, move_delta, synthetic = opt
        variants = [(r, r["variants"][r["links"][str((j, e))]]) for r in rows]
        total = {}
        cache = {}
        for add, change, margin in product(ADD, CHANGE, MARGIN):
            delta = np.zeros(4)
            for r, v in variants:
                choices = tuple(
                    i
                    for i, (action, s, m, _) in enumerate(v["offers"])
                    if action != "drop"
                    and s >= (add if action == "add" else change)
                    and m >= margin
                )
                if not choices:
                    continue
                key = (r["id"], choices)
                if key not in cache:
                    gr, _, _ = model.assign_roles(
                        v["graph"],
                        [v["offers"][i] for i in choices],
                        dict(add=0.0, change=0.0, margin=0.0),
                    )
                    cache[key] = metrics(gr, r["ref"], r["g"]) - v["counts"]
                delta += cache[key]
            total[add, change, margin] = delta

        def merit(item):
            (ad, ch, ma), d = item
            return (d[0] >= 0 and d[1] <= 0 and d[2] >= -0.01, objective(d), ad, ch, ma)

        (add, change, margin), delta = max(total.items(), key=merit)
        rules[mode] = dict(junction=j, eave=e, add=add, change=change, margin=margin)
        book[mode] = dict(
            roofs=len(rows),
            alignmentDelta=move_delta.tolist(),
            roleDelta=delta.tolist(),
            eaveCalibration=dict(improved=synthetic[0], worsened=synthetic[1], threshold=e),
        )
        print(mode, rules[mode], book[mode], flush=True)
    atomic_json(
        OUT / "calibration.json",
        dict(metrics=["matches", "false", "coveredM", "full"], rules=rules, results=book),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "select"))
    if p.parse_args().stage == "data":
        jobs = [j for j in fit.prev.fit.dev.batches() if j[0] == "calibration"]
        with ProcessPoolExecutor(5, initializer=fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, jobs))
    else:
        calibrate()
