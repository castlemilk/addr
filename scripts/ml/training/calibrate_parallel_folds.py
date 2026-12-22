"""Select parallel-fold withdrawals on separate locations, with surveyed double-fold controls."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product

import cv2
import numpy as np
from shapely.geometry import mapping, shape

from .. import roof_parallel_folds as model
from ..scene_training import atomic_json
from .evaluate_valley_network import layers
from .fit_parallel_folds import controls
from .fit_valley_network import WORK as DEV
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import WORK, areas, compressed, records, saved
from .score_parallel_folds import delta, scored

GROUPS = (*model.KINDS, "mixed")
OFF = dict(probability=1.01, margin=1.0, native="off", wing="off")


def operating_points(group):
    optics = {"mixed": ("off",), "valley": ("off", "corroborated", "clear")}.get(
        group, ("off", "clear")
    )
    limits = [(1.01, 1.0), *product((0.50, 0.68, 0.82, 0.92, 0.97, 0.99), (0.15, 0.35))]
    return [
        dict(probability=q, margin=m, native=n, wing=w)
        for (q, m), n, w in product(
            limits, optics, ("off", "joined", "single") if group == "ridge" else ("off",)
        )
    ]


def pack(pair):
    return {**asdict(pair), "features": pair.features.tolist()}


def unpack(row):
    return model.Pair(**{**row, "features": np.asarray(row["features"], dtype=np.float32)})


def key(p):
    return tuple(np.asarray(p).flatten())


def collect(job):
    cv2.setNumThreads(1)
    out = []
    for uid, photo, roof, g, refs, clf, old in records("validation", job):
        frame = model.Aerial(photo, roof, g)
        tiers = layers(old)
        pairs = {t: [pack(p) for p in model.inspect(v, frame)] for t, v in tiers.items()}
        axes = {key(r["points"]): r["points"] for v in tiers.values() for r in v["lines"]}
        cl = (
            []
            if clf is None or not axes
            else [[p, int(c)] for p, c in zip(axes.values(), clf(list(axes.values())), strict=True)]
        )
        graph, checked, real = (
            controls(frame, refs) if clf is None else ({"lines": [], "apexes": []}, [], [])
        )
        out.append(
            dict(
                id=case_keys(job, [uid])[0],
                roof=mapping(roof),
                g=g,
                refs=refs,
                complete=clf is None,
                classified=cl,
                layers={t: {"lines": v["lines"], "apexes": v["apexes"]} for t, v in tiers.items()},
                pairs=pairs,
                controls=dict(graph=graph, pairs=[pack(p) for p in checked], real=real),
            )
        )
    p = WORK / "ballots" / ("-".join(job) + ".json.gz")
    compressed(
        p, dict(model=digest(model.__file__), parent=digest(model.parent.REGISTRATION), rows=out)
    )
    print("validation observations", job[0], len(out), flush=True)
    return p


class Ballot:
    def __init__(self, row, weights):
        self.row = row
        self.roof = shape(row["roof"])
        self.cache = {}
        self.scores = {}
        self.labels = {key(p): v for p, v in row["classified"]}
        self.layers = {**row["layers"], "controls": row["controls"]["graph"]}
        self.inspection = {}
        for t, packed in [*row["pairs"].items(), ("controls", row["controls"]["pairs"])]:
            pairs = [unpack(p) for p in packed]
            self.inspection[t] = (pairs, model.rate(pairs, weights))

    def classify(self, points):
        return np.array([self.labels[key(p)] for p in points], int)

    def quality(self, rows):
        ids = tuple((r["kind"], key(r["points"])) for r in rows)
        if ids not in self.scores:
            self.scores[ids] = scored(
                self.row["refs"],
                rows,
                self.roof,
                self.row["g"],
                self.row["complete"],
                None if self.row["complete"] else self.classify,
                self.cache,
            )
        return self.scores[ids]

    def trial(self, policy, group=None):
        change = Counter()
        for t, (pairs, prob) in self.inspection.items():
            layer = self.layers[t]
            if group:
                ids = [
                    i
                    for i, p in enumerate(pairs)
                    if model.category(layer["lines"], *p.indices) == group
                ]
                if not ids:
                    continue
                pairs = [pairs[i] for i in ids]
                prob = prob[ids]
            if not pairs:
                continue
            result = model.resolve(layer, pairs, prob, policy)
            if not result["parallelResolutions"]:
                continue
            if t == "controls":
                deleted = {r["withdrawn"] for r in result["parallelResolutions"]}
                dropped = {i for i, r in enumerate(layer["lines"]) if r["id"] in deleted}
                change["surveyNeighboursLost"] += sum(
                    i in dropped or j in dropped for i, j in self.row["controls"]["real"]
                )
            else:
                change.update(delta(self.quality(layer["lines"]), self.quality(result["lines"])))
        return change


def area_curves(args):
    job, policies = args
    with np.load(WORK / "weights.npz", allow_pickle=False) as f:
        weights = dict(f)
    src = saved(WORK / "ballots" / ("-".join(job) + ".json.gz"))
    if src["model"] != digest(model.__file__) or src["parent"] != digest(model.parent.REGISTRATION):
        raise ValueError("The validation evidence changed")
    curves = [Counter() for _ in policies]
    ids = []
    controls_count = 0
    for r in src["rows"]:
        ids.append(r["id"])
        controls_count += len(r["controls"]["real"])
        obs = Ballot(r, weights)
        for i, (group, policy) in enumerate(policies):
            curves[i].update(obs.trial(policy, group))
    return ids, curves, controls_count


def audit(policies, workers):
    ids = []
    total = 0
    by_region = {r: [Counter() for _ in policies] for r in ("Bern", "Christchurch")}
    with ProcessPoolExecutor(workers) as pool:
        for keys, cs, n in pool.map(area_curves, [(j, policies) for j in areas("validation")]):
            ids.extend(keys)
            total += n
            if keys:
                for into, counts in zip(by_region[keys[0][0]], cs, strict=True):
                    into.update(counts)
    return ids, total, by_region


def safe(regions):
    return all(
        not c["lost"]
        and not c["eavesLost"]
        and not c["referencePairsLost"]
        and not c["surveyNeighboursLost"]
        and c["confirmed"] >= 0
        and c["metres"] <= max(0.35, 0.12 * c["removed"])
        for c in regions
    )


def select(workers):
    fit = json.loads((WORK / "fit.json").read_bytes())
    base = dict.fromkeys(GROUPS, OFF)
    trials = [(k, {**base, k: rule}) for k in GROUPS for rule in operating_points(k)]
    ids, num, curves = audit(trials, workers)
    dev = json.loads((DEV / "dev-ids.json").read_bytes())
    if sorted(ids) != sorted(dev["validation"]) or set(map(tuple, ids)) & set(
        map(tuple, fit["ids"])
    ):
        raise ValueError("Validation roof roster changed or overlaps training")
    selected = {}
    for k in GROUPS:
        choices = []
        for i, (group, p) in enumerate(trials):
            if group != k:
                continue
            regs = [v[i] for v in curves.values()]
            r = Counter()
            for c in regs:
                r.update(c)
            if safe(regs):
                rule = p[k]
                # Prefer fewer confirmed errors, then fewer unresolved duplicates,
                # with the strictest learned cutoff for otherwise identical outcomes.
                choices.append(
                    (
                        (
                            r["confirmed"],
                            r["removed"],
                            -r["metres"],
                            rule["probability"],
                            rule["margin"],
                            ("off", "single", "joined").index(rule["wing"]),
                            ("off", "corroborated", "clear").index(rule["native"]),
                        ),
                        rule,
                    )
                )
        selected[k] = max(choices, key=lambda item: item[0])[1]
    _, _, final = audit([(None, selected)], workers)
    counts = {k: v[0] for k, v in final.items()}
    if not safe(counts.values()):
        # Retained winners can change which competing line a second decision may remove.
        # Recheck whole drawings with subsets of the passing groups.
        combos = [
            (None, {k: selected[k] if keep else OFF for k, keep in zip(GROUPS, bits, strict=True)})
            for bits in product((False, True), repeat=len(GROUPS))
        ]
        _, _, rows = audit(combos, workers)
        good = []
        for i in range(len(combos)):
            vals = [v[i] for v in rows.values()]
            if safe(vals):
                good.append(
                    ((sum(c["confirmed"] for c in vals), sum(c["removed"] for c in vals)), i)
                )
        _, index = max(good)
        selected = combos[index][1]
        counts = {k: v[index] for k, v in rows.items()}
    weights = WORK / "weights.npz"
    wsha = digest(weights)
    if fit["weights"] != wsha or fit["model"] != digest(model.__file__):
        raise ValueError("Training and validation use different models")
    name = "parallel-folds-v15-" + wsha[:16] + ".npz"
    target = model.REGISTRATION.with_name(name)
    if not target.exists():
        shutil.copyfile(weights, target)
    if digest(target) != wsha:
        raise ValueError("Release weight file differs")

    def id_hash(keys):
        return hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest()

    card = dict(
        version=model.VERSION,
        model=digest(model.__file__),
        parent=digest(model.parent.REGISTRATION),
        evidence=model.evidence_hashes(),
        weights=wsha,
        weightsFile=name,
        features=list(model.FEATURES),
        policy=selected,
        training={k: v for k, v in fit.items() if k not in ("ids", "model", "weights")},
        trainingIds=id_hash(fit["ids"]),
        validation=dict(
            roofs=len(ids), ids=id_hash(ids), surveyedNeighbourPairs=num, byRegion=counts
        ),
    )
    atomic_json(model.REGISTRATION, card)
    print("Selected", selected, "validation", counts, "surveyed neighbours", num, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "select"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "prepare":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(collect, areas("validation")))
    else:
        select(args.workers)
