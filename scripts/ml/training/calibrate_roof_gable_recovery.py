"""Freeze combined decisions for gable recovery, typed face edges and short hip-cap ridges."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image

from .. import roof_fold_refinement as model
from ..scene_training import atomic_json
from . import calibrate_roof_fold_refinement as cal
from . import fit_roof_fold_refinement as fit
from .prepare_parallel_folds import compressed, saved

OUT, WORK = fit.OUT, fit.WORK
GABLE = (0.11, 0.16, 0.24, 0.36, 0.47, 0.58, 0.69, 0.80, 0.91, 2.0)
PAIR = (0.52, 0.68, 0.80, 0.90, 0.97, 2.0)
DROP = (0.76, 0.84, 0.90, 0.94, 0.97, 2.0)


def cap_gate():
    by_split = {}
    rules = {}
    for a, t, i, _ in fit.prev.fit.dev.batches():
        for r in saved(WORK / "development" / f"gable-{a}-{t}-{i}.json.gz"):
            if r["controls"]:
                by_split.setdefault((r["mode"], r["split"]), []).append(r)
    book = {}
    for mode in fit.MODES:
        candidates = []
        for cut in (0.06, 0.12, 0.18, 0.25, 0.36, 0.50, 2.0):
            record = {}
            for split in ("train", "calibration"):
                rows = by_split.get((mode, split), [])
                shifts = [
                    (d, new if gain >= cut else d) for r in rows for gain, d, new in r["controls"]
                ]
                record[split] = dict(
                    roofs=len({r["id"] for r in rows}),
                    trials=len(shifts),
                    totalErrorBeforeM=sum(d for d, n in shifts),
                    totalErrorAfterM=sum(n for d, n in shifts),
                    healed=sum(d - n > 0.06 for d, n in shifts),
                    worsened=sum(n - d > 0.06 for d, n in shifts),
                    cleanMoved=sum(n > 0.10 for d, n in shifts if d < 0.0001),
                )
            tr = record["train"]
            val = record["calibration"]
            if cut < 2 and (
                min(tr["roofs"], val["roofs"]) < 3
                or tr["healed"] < 3
                or val["cleanMoved"]
                or tr["cleanMoved"]
            ):
                continue
            merit = val["totalErrorBeforeM"] - val["totalErrorAfterM"] - 0.16 * val["worsened"]
            candidates.append((merit, cut, record))
        _, rules[mode], book[mode] = max(candidates, key=lambda q: q[:2])
    atomic_json(OUT / "cap-calibration.json", dict(policy=rules, checks=book))


def packet(job):
    a, t, i, _ = job
    inputs = saved(WORK / "development" / f"{a}-{t}-{i}.json.gz")
    originals = {r["id"]: r for r in saved(fit.prev.fit.dev.path(job))["rows"]}
    tile = fit.prev.fit.roster.tile_surface(t)
    rules = json.loads((OUT / "calibration.json").read_bytes())["rules"]
    caps = json.loads((OUT / "cap-calibration.json").read_bytes())["policy"]
    weights = model.load_heads(model.DIGEST(model.WEIGHTS))
    gw = model.gable_heads(model.DIGEST(model.GABLE_WEIGHTS))
    rows = []
    for r in inputs:
        if "aerial" not in r:
            continue
        roof, g, _, surface, ref = fit.context(originals[r["id"]], tile)
        with Image.open(fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")) as im:
            for mode, src in zip(fit.MODES, (None, surface), strict=True):
                if mode not in r:
                    continue
                base = r[mode]
                obs, _, h = model.inputs(im, roof, g, src, weights)
                gr, _, _ = model.geometry.align(base, obs, h, rules[mode])
                gr, _ = model.cap_align(gr, obs, h["fold"], caps[mode])
                offres = model.role_offers(obs, gr, h["role"]) + model.pairs.offers(
                    obs, gr, h["fold"], model.pair_heads(model.DIGEST(model.PAIR_WEIGHTS))[mode]
                )
                old = cal.metrics(gr, ref, g)
                candidate = model.gables.offer(obs, gr, h["fold"], gw[mode])
                cg = None
                if candidate is not None:
                    s, path = candidate
                    new = model.gables.draw(gr, roof, g, path)
                    if new is not gr:
                        cg = [s, (cal.metrics(new, ref, g) - old).tolist()]
                rows.append(
                    dict(
                        id=r["id"],
                        mode=mode,
                        g=g,
                        graph=cal.compact(gr),
                        ref=r["ref"],
                        base=old.tolist(),
                        initial=cal.metrics(base, ref, g).tolist(),
                        offers=offres,
                        gable=cg,
                    )
                )
    compressed(WORK / f"release-{t}-{i}.json.gz", rows)


def select():
    book = {}
    rules = json.loads((OUT / "calibration.json").read_bytes())["rules"]
    caps = json.loads((OUT / "cap-calibration.json").read_bytes())["policy"]
    cases = [r for p in sorted(WORK.glob("release-*.json.gz")) for r in saved(p)]
    for mode in fit.MODES:
        rows = [r for r in cases if r["mode"] == mode]
        if len(rows) != len(set(r["id"] for r in rows)) or not rows:
            raise ValueError("Bad final calibration roster")
        delta0 = sum((np.subtract(r["base"], r["initial"]) for r in rows), np.zeros(4))
        crest = {
            cut: sum(
                (np.array(r["gable"][1]) for r in rows if r["gable"] and r["gable"][0] >= cut),
                np.zeros(4),
            )
            for cut in GABLE
        }

        # Validate each family in isolation. A batch of removed duplicates must
        # never fund speculative new ridges on other buildings.
        def isolated(action, cut, margin, rows=rows):
            d = np.zeros(4)
            for r in rows:
                chosen = [
                    o for o in r["offers"] if o[0] == action and o[1] >= cut and o[2] >= margin
                ]
                if not chosen:
                    continue
                gr, _, _ = model.assign_roles(r["graph"], chosen, {action: 0.0, "margin": 0.0})
                d += cal.metrics(gr, r["ref"], r["g"]) - r["base"]
            return d

        def supported(action, cut, margin):
            if cut == 2.0:
                return True
            matches, fp, length, full = isolated(action, cut, margin)
            if action in ("add", "change"):
                return matches >= 1 and fp <= matches and length >= 0
            return fp < 0 and matches >= 0 and full >= 0 and length >= max(-0.35, fp * 0.032)

        grids = {"add": (0.23, 0.30, *cal.ADD), "change": cal.CHANGE, "drop": DROP, "pair": PAIR}
        allowed = {
            (name, margin): [cut for cut in cuts if supported(name, cut, margin)]
            for name, cuts in grids.items()
            for margin in cal.MARGIN
        }
        crest = {
            cut: d
            for cut, d in crest.items()
            if cut == 2.0 or (d[0] >= 2 and d[0] >= 2 * d[1] and d[2] > 0)
        }
        role_total = {}
        cache = {}
        for add, change, drop, margin, pair in product(
            (0.23, 0.30, *cal.ADD), cal.CHANGE, DROP, cal.MARGIN, PAIR
        ):
            policy = dict(add=add, change=change, drop=drop, margin=margin, pair=pair)
            if any(policy[name] not in allowed[name, margin] for name in grids):
                continue
            delta = np.zeros(4)
            for r in rows:
                if not r["offers"]:
                    continue
                selected = tuple(
                    i
                    for i, (act, s, m, _) in enumerate(r["offers"])
                    if s >= policy[act] and m >= margin
                )
                if not selected:
                    continue
                key = (r["id"], selected)
                if key not in cache:
                    gr, _, _ = model.assign_roles(
                        r["graph"],
                        [r["offers"][i] for i in selected],
                        dict(add=0.0, change=0.0, drop=0.0, margin=0.0, pair=0.0),
                    )
                    cache[key] = cal.metrics(gr, r["ref"], r["g"]) - r["base"]
                delta += cache[key]
            role_total[add, change, drop, margin, pair] = delta
        best = None
        for (add, change, drop, margin, pair), delta in role_total.items():
            for gc, dg in crest.items():
                gained = delta + dg
                hit, fp, length, full = gained
                gain = (
                    hit >= 0 and fp <= 0 and length >= -0.35 and full >= 0,
                    4 * hit - 0.85 * fp + 0.14 * length + 0.55 * full,
                    gc,
                    drop,
                    add,
                    change,
                    margin,
                )
                if best is None or gain > best[0]:
                    best = (
                        gain,
                        dict(
                            add=add,
                            change=change,
                            drop=drop,
                            margin=margin,
                            gable=gc,
                            cap=caps[mode],
                            pair=pair,
                        ),
                        gained,
                    )
        rules[mode].update(best[1])
        book[mode] = dict(
            roofs=len(rows), alignmentDelta=delta0.tolist(), seamAndGableDelta=best[2].tolist()
        )
        print(mode, rules[mode], book[mode], flush=True)
    atomic_json(
        OUT / "release-calibration.json",
        dict(metrics=["matches", "false", "coveredM", "full"], rules=rules, results=book),
    )
    files = (
        "training",
        "gable-training",
        "pair-training",
        "calibration",
        "cap-calibration",
        "release-calibration",
    )
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            rules=rules,
            packets={f: model.DIGEST(OUT / (f + ".json")) for f in files},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "select"))
    if p.parse_args().stage == "data":
        cap_gate()
        jobs = [j for j in fit.prev.fit.dev.batches() if j[0] == "calibration"]
        with ProcessPoolExecutor(5, initializer=fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, jobs))
    else:
        select()
