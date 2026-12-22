"""Paired survey test with unmodified photos and controlled outline omissions."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from scipy.special import expit
from shapely.geometry import shape

from ..roof_interior_valleys import logits
from ..roof_missing_wings import design, proposals
from ..roof_patch_support import features, maps, verified_scores
from .select_patch_support import load_net
from .train_level_support import (
    OUT,
    SUPPORT,
    WORK,
    development,
    image,
    isolated,
    losses,
    read,
    replication,
    roof_data,
    shifted_side,
    table,
    write,
)
from .train_patch_support import PRIOR

GROUPS = ["calibration", "survey", "repeat", "confirmation"]


def start():
    global net, first, second, policy
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = load_net()
    first = dict(np.load(PRIOR / "completion.npz"))
    second = dict(np.load(SUPPORT / "choice.npz"))
    policy = read(SUPPORT / "policy.json")


def baseline(args):
    idx, s = args
    r, q = s["input"], s["reference"]
    g = r["metresPerPixel"]
    top = shape(q["levels"][0]["outline"])
    if not top.is_valid or top.interiors or top.area * g * g < 30:
        return None
    seed = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
    base = top.simplify(0.12 / g)
    rgb = np.asarray(image(r))
    opts = []
    keys = []
    for name, roof in [
        ("complete", base),
        *losses(base, g, seed),
        *shifted_side(base, g, np.random.default_rng(seed + 148)),
    ]:
        kind = ["complete", "corner", "wing", "side"].index(name)
        add = proposals(rgb, roof, g)
        opts += add
        keys += [idx * 10 + kind] * len(add)
    if not opts:
        return None
    x = features(rgb, g, opts, maps(net, rgb, g))
    before = expit(logits(design(rgb, g, opts), first))
    prob = expit(logits(x, second))
    prev = verified_scores(x, prob, before, first["floors"], second["floors"], policy)[0]
    return np.column_stack([keys, x[:, 0], prev, prob, before, x[:, 2], x[:, 4], x[:, -42:-37]])


def prepare(groups):
    validation = development("validation")
    with ProcessPoolExecutor(4, initializer=start) as pool:
        for group in groups:
            src = (
                enumerate(isolated(group))
                if group in ("confirmation", "unseen")
                else roof_data(group, replication() if group == "repeat" else validation)
            )
            rows = []
            for i, arr in enumerate(pool.map(baseline, src, chunksize=14)):
                if arr is not None:
                    rows.append(arr)
                if i % 500 == 499:
                    print(group, i + 1, flush=True)
            a = np.vstack(rows)
            _, t, _ = table(group)
            np.testing.assert_array_equal(a[:, :2], t[:, [0, 2]])
            np.save(WORK / (group + "-prev.npy"), a)
            print(group, a.shape, flush=True)


def check_roof(args):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from ..roof_level_support import axes, decide, segments

    cv2.setNumThreads(1)
    idx, s, parts, model = args
    r, q = s["input"], s["reference"]
    g = r["metresPerPixel"]
    top = shape(q["levels"][0]["outline"])
    seed = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
    base = top.simplify(0.12 / g)
    rgb = np.asarray(image(r))
    lines = segments(rgb, g)
    others = [shape(level["outline"]).buffer(0) for level in q["levels"][1:]]
    lower = unary_union(others).difference(top) if others else None
    result = {}
    for name, p in [
        ("complete", base),
        *losses(base, g, seed),
        *shifted_side(base, g, np.random.default_rng(seed + 148)),
    ]:
        kind = ["complete", "corner", "wing", "side"].index(name)
        key = idx * 10 + kind
        if key not in parts:
            continue
        t, x, a, risk = parts[key]
        opts = proposals(rgb, p, g)
        if len(opts) != len(x):
            raise ValueError("Candidate mismatch")
        np.testing.assert_allclose(
            [Polygon(o.points).area * g * g for o in opts], t[:, 6], atol=1e-6
        )
        prev = int(x[:, 0].argmax()) if x[:, 0].max() >= 0 else None
        decision = decide(p, g, opts, x, a, risk, model, prev, lines, axes(lines, p.bounds))
        current = decision["index"]
        row = {"route": decision["route"]}
        for stage, i in (("old", prev), ("new", current)):
            hit = merged = added = wrong = False
            if i is not None:
                added = True
                precision = float(t[i, 3])
                overlap = float(t[i, 4])
                other = float(t[i, 5])
                if stage == "new" and decision["adjustment"]:
                    after = Polygon(decision["adjustment"]["ring"])
                    diff = after.difference(p)
                    needed = base.difference(p)
                    covered = diff.intersection(needed).area
                    precision = covered / diff.area
                    overlap = covered / (
                        needed.area
                        + diff.area
                        - covered
                        + base.intersection(p.difference(after)).area
                    )
                    other = diff.intersection(lower).area / diff.area if lower is not None else 0
                hit = overlap >= 0.65
                merged = other >= 0.15
                wrong = precision < 0.65
            row[stage] = dict(changed=added, hit=hit, merged=merged, falseAddition=wrong)
        result[key] = row
    return result


def compare(groups, filename):
    from collections import Counter, defaultdict

    from ..roof_level_support import routes
    from .train_level_support import infer

    model = read(OUT / "model.json")
    heads = {k: dict(np.load(OUT / (k + ".npz"))) for k in model["heads"]}
    result = {}
    validation = development("validation")
    with ProcessPoolExecutor(4) as pool:
        for group in groups:
            x, t, jobs = table(group)
            pr = np.load(WORK / (group + "-prev.npy"))
            np.testing.assert_array_equal(pr[:, :2], t[:, [0, 2]])
            a, risk = [infer(x, heads[name]) for name in ("surface", "level")]
            _, high, _, taper = routes(t[:, 2] > 0, a, risk, pr[:, 2:], model["floors"])
            active = np.unique(t[high | taper | (pr[:, 2] >= 0), 0])
            parts = defaultdict(dict)
            indices = defaultdict(list)
            for i, key in enumerate(t[:, 0]):
                indices[int(key)].append(i)
            for key in active.astype(int):
                ids = indices[key]
                parts[key // 10][int(key)] = (t[ids], pr[ids, 2:], a[ids], risk[ids])
            src = (
                enumerate(isolated(group))
                if group in ("confirmation", "unseen")
                else roof_data(group, replication() if group == "repeat" else validation)
            )
            rows = [(idx, s, parts[idx], model) for idx, s in src if idx in parts]
            checked = {}
            for chunk in pool.map(check_roof, rows, chunksize=10):
                checked.update(chunk)
            if set(checked) != set(active):
                raise ValueError("Inconsistent test coverage")
            both = {}
            for stage in ("old", "new"):
                aggregate = {}
                for kind, name in enumerate(("complete", "corner", "wing", "side")):
                    selected = jobs[jobs[:, 1] == kind]
                    stats = Counter()
                    for k in selected[:, 0]:
                        if k in checked:
                            stats.update(checked[k][stage])
                    aggregate[name] = dict(
                        count=len(selected),
                        **{
                            key: stats[key] for key in ("changed", "hit", "merged", "falseAddition")
                        },
                    )
                both[stage] = aggregate
            both["separate"] = int(jobs[jobs[:, 1] == 0, 2].sum())
            both["routes"] = dict(Counter(v["route"] for v in checked.values()))
            write(OUT / (group + "-checks.json"), {str(k): v for k, v in checked.items()})
            result[group] = both
            print(group, both, flush=True)
    write(OUT / filename, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage", nargs="?", default="all", choices=["prepare", "compare", "all", "unseen"]
    )
    args = ap.parse_args()
    if args.stage in ("prepare", "all"):
        prepare(GROUPS)
    if args.stage in ("compare", "all"):
        compare(GROUPS, "survey.json")
    if args.stage in ("unseen", "all"):
        prepare(["unseen"])
        compare(["unseen"], "unseen.json")
