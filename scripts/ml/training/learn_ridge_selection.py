"""Fit distinct decisions for ridge presence, finite endpoints and unsupported metres on separate roof pairs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import LineString
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import ridge_selection as model
from . import learn_boundary_ridges as parent
from . import ridge_selection_roofs as data

cases, old, OUT, WORK = data.cases, data.old, data.OUT, data.WORK


def inputs(r):
    im = cases.image(r)
    shell = cases.prior.footprint(r["sourceEave"])
    peer = cases.prior.footprint(r["peerEave"])
    frame = model.field.view(im, shell, peer, r["g"])
    return im, shell, frame


def mapfile(r):
    return WORK / "maps" / (r["source"] + "-" + r["peer"] + ".npz")


def maps(rows):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    (WORK / "maps").mkdir(parents=True, exist_ok=True)
    weight = data.sha(OUT / "joined-field.npz")
    for start in range(0, len(rows), 12):
        todo = []
        for r in rows[start : start + 12]:
            _, _, f = inputs(r)
            signature = hashlib.sha256(f["x"].tobytes() + weight.encode()).hexdigest()
            path = mapfile(r)
            if path.exists():
                with np.load(path, allow_pickle=False) as a:
                    if str(a["signature"]) == signature:
                        continue
            todo.append((f, signature, path))
        if todo:
            heat = model.field.predict([f for f, _, _ in todo])
            for (_, sig, path), h in zip(todo, heat, strict=True):
                np.savez_compressed(path, heat=h, signature=sig)


def lane_targets(pack, refs):
    gold = [(q["source"], q["peer"], LineString(q["source"]), LineString(q["peer"])) for q in refs]
    cache = {}

    def agreement(p, q, s):
        key = (p.tobytes(), q.tobytes())
        if key not in cache:
            if abs(model.base.unit(p[1] - p[0]) @ model.base.unit(q[1] - q[0])) < 0.9848:
                cache[key] = (False, 0.0, 0.0, 0.0)
            else:
                a = LineString(p)
                matched, _ = parent.distance(p, q)
                covered = s.intersection(a.buffer(0.5, cap_style="flat")).length
                supported = a.intersection(s.buffer(0.5, cap_style="flat")).length
                f1 = 2 * covered * supported / max(0.01, covered * a.length + supported * s.length)
                cache[key] = (
                    matched,
                    f1,
                    supported / a.length,
                    np.linalg.norm(p - q, axis=1).max(),
                )
        return cache[key]

    labels = []
    for p in pack.proposals:
        matched = False
        finite = 0.0
        supported = 0.0
        for a, b, sa, sb in gold:
            hit, ns, _, ne = agreement(p.near, a, sa)
            far, fs, sup, fe = agreement(p.far, b, sb)
            supported = max(supported, sup)
            both = hit and far
            value = (
                0.42 * min(ns, fs)
                + 0.28 * fs
                + 0.18 * both
                + 0.12 * min(ns, fs) * np.exp(-0.65 * max(ne, fe))
            )
            finite = max(finite, value)
            matched |= both
        labels.append([int(matched), finite, 1.0 - supported])
    return np.array(labels, "float32")


def examples(job):
    split, r = job
    cv2.setNumThreads(1)
    if split not in ("train", "dev", "prior-dev"):
        raise ValueError("Only fitting geography may supply training examples")
    im, shell, frame = inputs(r)
    with np.load(mapfile(r), allow_pickle=False) as a:
        heat = a["heat"]
    result = []
    for reverse, pair in enumerate((r, parent.reverse(r))):
        shape = cases.prior.footprint(pair["sourceEave"])
        item = dict(id=pair["peer"], eave=pair["peerEave"], independentRidges=pair["peerLines"])
        pack = model.choices(
            im,
            shape,
            pair["g"],
            pair["sourceLines"],
            item,
            map_input=(frame, heat),
            with_strips=False,
        )
        refs, _ = cases.reference(pair)
        before = model.base.find(im, shape, pair["g"], pair["sourceLines"], [item])[1]
        baseline = cases.assess(before, refs, pair["g"])[0]
        q = dict(
            source=pair["source"],
            peer=pair["peer"],
            reverse=reverse,
            n=0,
            ng=0,
            truth=[e["peer"].tolist() for e in refs],
            base=baseline,
        )
        if pack is None:
            result.append((q, None))
            continue
        y = lane_targets(pack, refs)
        group_y = np.array([int(y[pack.group == i, 0].any()) for i in range(len(pack.context))])
        q.update(n=len(y), ng=len(group_y))
        arrays = dict(
            x=pack.x,
            y=y,
            context=pack.context,
            groupY=group_y,
            group=pack.group,
            paths=np.array([np.stack([p.near, p.far]) for p in pack.proposals]),
        )
        result.append((q, arrays))
    return result


def collect(split):
    rows = cases.records("dev") if split == "prior-dev" else data.records(split)
    maps(rows)
    with ProcessPoolExecutor(6) as pool:
        groups = [
            entry
            for v in pool.map(examples, [(split, r) for r in rows], chunksize=2)
            for entry in v
        ]
    arrays = [v for _, v in groups if v is not None]
    packed = {k: np.concatenate([v[k] for v in arrays]) for k in arrays[0]}
    np.savez_compressed(WORK / (split + ".npz"), **packed)
    old.corpus.save(WORK / (split + "-groups.json"), [q for q, _ in groups])
    print(
        split,
        "pairs",
        len(rows),
        "finite choices",
        len(packed["x"]),
        "present lanes",
        packed["groupY"].sum(),
        "/",
        len(packed["groupY"]),
        flush=True,
    )


def packed(split, enriched=True):
    rows = old.read(WORK / (split + "-groups.json"))
    with np.load(WORK / (split + ".npz"), allow_pickle=False) as a:
        values = dict(a)
    if enriched:
        with np.load(WORK / (split + "-optical.npz"), allow_pickle=False) as a:
            if str(a["weights"]) != data.sha(OUT / "joined-strips.npz"):
                raise ValueError("Fitting examples use different native-image weights")
            values.update(x=a["x"], context=a["context"])
    return rows, values


def enrich(split):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    meta, packed_data = packed(split, False)
    rows = cases.records("dev") if split == "prior-dev" else data.records(split)
    index = {(p["source"], p["peer"]): p for r in rows for p in (r, parent.reverse(r))}
    xs, contexts = [], []
    n = ng = 0
    for row in meta:
        end = n + row["n"]
        eg = ng + row["ng"]
        if end > n:
            r = index[row["source"], row["peer"]]
            im = cases.image(r)
            a, b = [cases.prior.footprint(r[key]) for key in ("sourceEave", "peerEave")]
            x, ctx = model.strips.enrich(
                im,
                packed_data["paths"][n:end],
                r["g"],
                a,
                b,
                packed_data["x"][n:end],
                packed_data["group"][n:end],
                packed_data["context"][ng:eg],
            )
            xs.append(x)
            contexts.append(ctx)
        n = end
        ng = eg
    np.savez_compressed(
        WORK / (split + "-optical.npz"),
        x=np.concatenate(xs),
        context=np.concatenate(contexts),
        weights=data.sha(OUT / "joined-strips.npz"),
    )
    print(split, n, "native finite line strips", flush=True)


def regressions(heads):
    """Use the historical positive and negative as regressions for calibration."""
    cases_to_check = []
    for chimney in (True, False):
        folder = model.base.base.OUT if chimney else model.base.OUT
        name = "chimney-blind-input.json" if chimney else "height-step-input.json"
        r = old.read(folder / name)
        g = r["metresPerPixel"]
        shell = cases.prior.footprint(r["eave"])
        reference = (
            np.asarray(old.read(folder / "chimney-check.json")["farSide"][0]["mark"]) * g
            if chimney
            else None
        )
        with Image.open(
            folder / ("chimney-native.png" if chimney else "height-step-original.png")
        ) as im:
            lines = (
                model.base.base.trace(im, shell, g, r["lines"])[0]
                if chimney
                else r["independentSourceRidges"]
            )
            for item in r["adjoiningRoofs"]:
                pack = model.choices(im, shell, g, lines, item)
                if pack is None:
                    continue
                good = {
                    j
                    for j, p in enumerate(pack.proposals)
                    if reference is not None
                    and np.linalg.norm(p.far - reference, axis=1).max() < 0.5
                }
                cases_to_check.append((pack, model.ratings(pack, heads), good))
    if not any(q[2] for q in cases_to_check):
        raise ValueError("No equivalent chimney continuation exists in the calibration pool")
    return cases_to_check


def fit():
    torch.set_num_threads(2)
    trains, ds = packed("train")
    devs, vs = packed("dev")
    earlier, cached = packed("prior-dev")
    devs = devs + earlier
    vs = {k: np.concatenate([vs[k], cached[k]]) for k in vs}
    weights = {}
    heads = {}
    weight = []
    group_weight = []
    for r in trains:
        if r["n"]:
            weight.extend([1 / np.sqrt(r["n"])] * r["n"])
            group_weight.extend([1 / np.sqrt(r["ng"])] * r["ng"])
    w = np.array(weight)
    w /= w.mean()
    gw = np.array(group_weight)
    gw /= gw.mean()
    for name in ("crossing", "match", "finite", "unsupported"):
        classifier = name in ("crossing", "match")
        train = HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
        learner = train(
            max_iter=150 if name != "crossing" else 95,
            max_leaf_nodes=15,
            min_samples_leaf=14 if name != "crossing" else 8,
            max_depth=4,
            learning_rate=0.065,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=7913,
        )
        if name == "crossing":
            x = ds["context"]
            y = ds["groupY"]
            row_w = gw
            test = vs["context"]
        else:
            x = ds["x"]
            y = ds["y"][:, {"match": 0, "finite": 1, "unsupported": 2}[name]]
            row_w = w
            test = vs["x"]
        learner.fit(x, y, sample_weight=row_w)
        head = parent.fit.previous.prior.trees.export(learner)
        heads[name] = head
        actual = (
            model.base.base.core.prob(head, test)
            if classifier
            else model.base.base.core.parent.endpoint_score(head, test)
        )
        expected = learner.predict_proba(test)[:, 1] if classifier else learner.predict(test)
        if not np.allclose(actual, expected, atol=1e-7):
            raise ValueError("Exported model differs: " + name)
        path = OUT / (name + ".npz")
        np.savez_compressed(path, **head)
        weights[name] = data.sha(path)
    calibrate(trains, ds, devs, vs, weights, heads)


def calibrate(trains, ds, devs, vs, weights, heads):
    groups = []
    n = ng = 0
    for r in devs:
        stop = n + r["n"]
        sg = ng + r["ng"]
        if r["n"]:
            pool = [
                model.base.Proposal(p[0], p[1], 0, None, None, None, None)
                for p in vs["paths"][n:stop]
            ]
            pack = model.Choices(pool, vs["x"][n:stop], vs["group"][n:stop], vs["context"][ng:sg])
            score = model.ratings(pack, heads)
        else:
            pack = score = None
        groups.append((r, pack, score, {}))
        n = stop
        ng = sg
    prior = np.array(
        [
            sum(r["base"][key] for r in devs)
            for key in ("misses", "false", "coveredM", "unsupportedM")
        ]
    )
    controls = regressions(heads)
    sweep = []
    for gate in np.arange(0.30, 0.90, 0.025):
        for cost in (0.10, 0.45, 0.85):
            for retention, minimum, offset, native_vote in (
                (r, m, o, nv)
                for r in (0.18, 0.43, 0.70)
                for m in (0.18, 0.45, 0.60)
                for o in (-0.08, 0, 0.08)
                for nv in (False, True)
            ):
                policy = dict(
                    gate=float(gate),
                    cost=cost,
                    minimum=minimum,
                    retention=retention,
                    unanchoredOffset=offset,
                    nativeVote=native_vote,
                )
                safe = True
                for example, belief, good in controls:
                    ids = model.select(example, belief, policy)[0]
                    if (good and (len(ids) != 1 or ids[0] not in good)) or (not good and ids):
                        safe = False
                        break
                if not safe:
                    continue
                tally = np.zeros(4)
                for r, pack, score, memo in groups:
                    key = (
                        tuple(sorted(model.select(pack, score, policy)[0]))
                        if pack is not None
                        else ()
                    )
                    if key not in memo:
                        ps = [pack.proposals[i].far.tolist() for i in key]
                        res = cases.measure(r["truth"], ps)
                        hits = len(res["matches"])
                        memo[key] = np.array(
                            [
                                len(r["truth"]) - hits,
                                len(ps) - hits,
                                res["coveredM"],
                                res["unsupportedM"],
                            ]
                        )
                    tally += memo[key]
                sweep.append((tally, policy))
    if not sweep:
        raise ValueError(
            "No development rule retained the chimney and rejected the surveyed flat step"
        )
    gains = [(v, p) for v, p in sweep if v[0] < prior[0] and v[2] > prior[2] and v[3] < prior[3]]
    budget = [(v, p) for v, p in gains if v[1] <= prior[1]]

    def benefit(row):
        misses, fp, length, unsupported = row[0]
        return -1.5 * misses - 1.2 * fp + 0.045 * length - 0.045 * unsupported

    best, policy = max(budget or gains or sweep, key=benefit)
    old.corpus.save(
        WORK / "development-options.json",
        [dict(metrics=v.tolist(), policy=p) for v, p in sorted(sweep, key=benefit, reverse=True)],
    )
    old.corpus.save(
        OUT / "selection.json",
        dict(
            parent=data.PARENT.name,
            field=data.sha(OUT / "joined-field.npz"),
            strips=data.sha(OUT / "joined-strips.npz"),
            weights=weights,
            policy=policy,
            trainPairs=len(trains) // 2,
            developmentPairs=len(devs) // 2,
            trainingChoices=len(ds["x"]),
            beforeDevelopment=prior.tolist(),
            afterDevelopment=best.tolist(),
            developmentBudgetMet=bool(budget),
            improvedRecallLengthAndUnsupported=bool(gains),
            passedHistoricalControls=len(sweep),
        ),
    )
    print(
        "development before",
        prior,
        "after",
        best,
        "policy",
        policy,
        "within budget",
        bool(budget),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "train",
            "dev",
            "prior-dev",
            "optical-train",
            "optical-dev",
            "optical-prior-dev",
            "fit",
        ),
    )
    s = parser.parse_args().stage
    if s == "fit":
        fit()
    elif s.startswith("optical-"):
        enrich(s.removeprefix("optical-"))
    else:
        collect(s)
