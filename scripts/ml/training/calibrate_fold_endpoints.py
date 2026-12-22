"""Choose the operating point on validation roofs and genuine or deliberately offset neighbours."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np
from shapely.geometry import mapping, shape

from .. import roof_fold_endpoints as model
from ..scene_training import atomic_json
from .calibrate_parallel_folds import key, pack, unpack
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import DEV, WORK, binding, iterator, jobs, labels, variants
from .fit_parallel_folds import controls
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compact, compressed, saved
from .score_parallel_folds import delta, scored

GROUPS = (*model.previous.KINDS, "mixed")
OFF = dict(confirm=1.01, add=1.01, margin=0.25, tipVeto=0.55, corroborate=True, spanProof=False)


def options():
    return [
        dict(OFF, confirm=c, add=a, spanProof=proof)
        for c, a, proof in product(
            (0.16, 0.38, 0.56, 0.72, 0.85, 0.93, 0.98, 1.01),
            (0.72, 0.80, 0.88, 0.94, 0.98, 1.01),
            (False, True),
        )
        if a >= c
    ]


def measure(frame, layer, pairs, parent):
    card, w = parent
    old = model.previous.resolve(layer, pairs, model.previous.rate(pairs, w), card["policy"])
    return old, [model.features(frame, layer, p) for p in pairs]


def collect(job):
    cv2.setNumThreads(1)
    parent = model.previous.registered(
        model.previous.REGISTRATION.read_bytes(), model.previous.parent.REGISTRATION.read_bytes()
    )
    items = []
    for uid, photo, roof, g, refs, clf, old in iterator("validation", job):
        frame = model.Aerial(photo, roof, g)
        graphs = {}
        data = {}
        for t, v in layers(old).items():
            graph = compact(v)
            pairs = model.previous.inspect(graph, frame)
            prior, x = measure(frame, graph, pairs, parent)
            graphs[t] = graph
            data[t] = dict(
                pairs=[pack(p) for p in pairs],
                v15=prior["parallelResolutions"],
                x=[a.tolist() for a in x],
            )
        graph, pairs, real = (
            controls(frame, refs) if clf is None else (dict(lines=[], apexes=[]), [], [])
        )
        prior, x = measure(frame, graph, pairs, parent)
        graphs["controls"] = graph
        data["controls"] = dict(
            pairs=[pack(p) for p in pairs],
            v15=prior["parallelResolutions"],
            x=[a.tolist() for a in x],
        )
        axes = {
            key(row["points"]): row["points"]
            for t in ("automatic", "review")
            for row in graphs[t]["lines"]
        }
        codes = (
            []
            if clf is None or not axes
            else [[p, int(c)] for p, c in zip(axes.values(), clf(list(axes.values())), strict=True)]
        )
        trials = []
        rng = np.random.default_rng(
            int(hashlib.sha256((uid + "validation-16").encode()).hexdigest()[:16], 16)
        )
        cache = {}
        for graph, _ in variants(frame, refs, rng):
            for p in model.previous.inspect(graph, frame):
                y = labels(p, graph, refs, g, clf, cache)
                if all(v < 0 for v in y):
                    continue
                bound = [binding(row, refs, g, clf, cache) for row in graph["lines"]]
                harmful = []
                for a, b in ((0, 1), (1, 0)):
                    aa, al = bound[a]
                    bb, bl = bound[b]
                    typed = {key for key in aa if key[0] == graph["lines"][a]["kind"]}
                    harmful.append(
                        bool(
                            set(bb) - typed
                            or any(
                                np.any((err < 0.60) & (aa[key] > 0.95))
                                for key, err in bb.items()
                                if key in typed
                            )
                            or (bl > 0 and al != bl and not typed)
                        )
                    )
                old_guess, x = measure(frame, graph, [p], parent)
                ids = [(v["kept"], v["withdrawn"]) for v in old_guess["parallelResolutions"]]
                trials.append(
                    dict(
                        group=model.previous.category(graph["lines"], *p.indices),
                        x=x[0].tolist(),
                        y=y,
                        harmful=harmful,
                        eligible=p.eligible,
                        previous=[("0", "1") in ids, ("1", "0") in ids],
                    )
                )
        items.append(
            dict(
                id=case_keys(job, [uid])[0],
                g=g,
                roof=mapping(roof),
                refs=refs,
                codes=codes,
                complete=clf is None,
                graphs=graphs,
                data=data,
                real=real,
                trials=trials,
            )
        )
    path = WORK / "validation" / ("-".join(job) + ".json.gz")
    compressed(
        path,
        dict(model=digest(model.__file__), parent=digest(model.previous.REGISTRATION), rows=items),
    )
    print("Validation features", job, len(items), flush=True)


def scores(r, rows, cache):
    k = tuple((v["kind"], key(v["points"])) for v in rows)
    if k not in cache["sets"]:
        classify = (
            None
            if r["complete"]
            else lambda pts: np.array([cache["labels"][key(p)] for p in pts], int)
        )
        cache["sets"][k] = scored(
            r["refs"], rows, cache["roof"], r["g"], r["complete"], classify, cache["metrics"]
        )
    return cache["sets"][k]


def assess(job, policies):
    raw = saved(WORK / "validation" / ("-".join(job) + ".json.gz"))
    if raw["model"] != digest(model.__file__) or raw["parent"] != digest(
        model.previous.REGISTRATION
    ):
        raise ValueError("Stale validation")
    with np.load(WORK / "weights.npz", allow_pickle=False) as z:
        w = dict(z)
    totals = [Counter() for _ in policies]
    ids = []
    real_count = 0
    # Process independent challenge pairs as arrays across the tile.
    trials = [v for r in raw["rows"] for v in r["trials"]]
    if trials:
        xx = np.array([r["x"] for r in trials], dtype="f")
        pred = model.infer(list(xx), w)
        yy = np.array([r["y"] for r in trials])
        harm = np.array([r["harmful"] for r in trials])
        old = np.array([r["previous"] for r in trials])
        ok = np.array([r["eligible"] for r in trials])
        groups = np.array([r["group"] for r in trials])
        for group in GROUPS:
            which = np.flatnonzero(groups == group)
            if not len(which):
                continue
            for idx in which:
                for j, (only, policy) in enumerate(policies):
                    if only and only != group:
                        continue
                    rule = policy[group]
                    for k in (0, 1):
                        if ok[idx, k] and model.policy_choice(
                            xx[idx, k], pred[idx, k], pred[idx, 1 - k], rule, old[idx, k]
                        ):
                            y = yy[idx, k]
                            if harm[idx, k]:
                                totals[j]["challengeLost"] += 1
                            totals[j][
                                "challengeRight"
                                if y == 1
                                else "challengeWrong"
                                if y == 0
                                else "challengeUnknown"
                            ] += 1
    for r in raw["rows"]:
        ids.append(r["id"])
        real_count += len(r["real"])
        cache = dict(
            roof=shape(r["roof"]), sets={}, metrics={}, labels={key(p): c for p, c in r["codes"]}
        )
        for tier, d in r["data"].items():
            if not d["pairs"]:
                continue
            graph = r["graphs"][tier]
            pairs = [unpack(p) for p in d["pairs"]]
            xx = [np.array(x, dtype="f") for x in d["x"]]
            pred = model.infer(xx, w)
            groups = {model.previous.category(graph["lines"], *p.indices) for p in pairs}
            prior = dict(parallelResolutions=d["v15"])
            for j, (only, policy) in enumerate(policies):
                if only and only not in groups:
                    continue
                new = model.decide(graph, pairs, prior, pred, xx, policy)
                if not new["parallelResolutions"]:
                    continue
                if tier == "controls":
                    gone = {v["withdrawn"] for v in new["parallelResolutions"]}
                    totals[j]["surveyLost"] += sum(
                        graph["lines"][a]["id"] in gone or graph["lines"][b]["id"] in gone
                        for a, b in r["real"]
                    )
                else:
                    totals[j].update(
                        delta(scores(r, graph["lines"], cache), scores(r, new["lines"], cache))
                    )
    return ids, real_count, totals


def area_job(arg):
    j, policies = arg
    return assess(j, policies)


def audit(trials, workers):
    all_ids = []
    control = 0
    regions = {}
    js = jobs("validation")
    with ProcessPoolExecutor(workers) as pool:
        for job, (ids, n, counts) in zip(
            js, pool.map(area_job, [(j, trials) for j in js]), strict=True
        ):
            all_ids += ids
            control += n
            key_ = (
                "Fresh Bern"
                if job[1] == "v16-bern"
                else "Bern"
                if job[1].endswith("bern")
                else "Christchurch"
            )
            totals = regions.setdefault(key_, [Counter() for _ in counts])
            for v, c in zip(totals, counts, strict=True):
                v.update(c)
    return all_ids, control, regions


def safe(counts):
    return all(
        not c["lost"]
        and not c["eavesLost"]
        and not c["referencePairsLost"]
        and not c["surveyLost"]
        and c["metres"] <= max(0.55, 0.22 * c["removed"])
        and c["challengeLost"] <= 0.025 * c["challengeRight"]
        for c in counts
    )


def select(workers):
    base = dict.fromkeys(GROUPS, OFF)
    trials = [(k, {**base, k: o}) for k in GROUPS for o in options()]
    ids, n, regions = audit(trials, workers)
    fit = read(WORK / "fit.json")
    peers = {tuple(j) for j in ids}
    if (
        peers & set(map(tuple, fit["ids"]))
        or len(peers) != len(ids)
        or not set(map(tuple, read(DEV / "dev-ids.json")["validation"])) <= peers
    ):
        raise ValueError("Validation data cross the training boundary")
    selected = {}
    for group in GROUPS:
        choices = []
        for i, (k, p) in enumerate(trials):
            if k != group:
                continue
            results = [v[i] for v in regions.values()]
            if safe(results):
                c = Counter()
                for v in results:
                    c.update(v)
                rule = p[k]
                choices.append(
                    (
                        (
                            c["confirmed"],
                            c["challengeRight"] - 12 * c["challengeLost"] - c["challengeWrong"],
                            c["unknown"],
                            -c["metres"],
                            rule["add"],
                            rule["confirm"],
                            rule["spanProof"],
                        ),
                        rule,
                    )
                )
        selected[group] = max(choices, key=lambda x: x[0])[1] if choices else OFF
    _, _, final = audit([(None, selected)], workers)
    checked = {k: v[0] for k, v in final.items()}
    if not safe(checked.values()):
        raise ValueError(f"Combined endpoint operating point failed validation: {checked}")
    weights = WORK / "weights.npz"
    sha = digest(weights)
    if fit["model"] != digest(model.__file__) or fit["weights"] != sha:
        raise ValueError("The fit and calibration differ")
    name = "fold-pairs-v16-" + sha[:16] + ".npz"
    dst = model.REGISTRATION.with_name(name)
    if not dst.exists():
        shutil.copyfile(weights, dst)
    if digest(dst) != sha:
        raise ValueError("Release weights differ")

    def fingerprint(items):
        return hashlib.sha256(json.dumps(sorted(items)).encode()).hexdigest()

    card = dict(
        version=model.VERSION,
        model=digest(model.__file__),
        parent=digest(model.previous.REGISTRATION),
        weightsFile=name,
        weights=sha,
        features=list(model.FEATURES),
        policy=selected,
        training={k: v for k, v in fit.items() if k != "ids"},
        trainIds=fingerprint(fit["ids"]),
        validation=dict(
            roofs=len(ids),
            fresh=len(peers) - len(read(DEV / "dev-ids.json")["validation"]),
            ids=fingerprint(ids),
            surveyPairs=n,
            results=checked,
        ),
    )
    atomic_json(model.REGISTRATION, card)
    print("Selected", selected, "validation", checked, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "select"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "prepare":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(collect, jobs("validation")))
    else:
        select(args.workers)
