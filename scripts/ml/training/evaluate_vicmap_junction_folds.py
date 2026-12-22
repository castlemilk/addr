"""Calibrate off-site, freeze unseen Vicmap predictions, then open human fold edits."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from .. import vicmap_junction_folds as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import mooroolbark_vicmap_corpus as corpus
from .bench_roof_line_field import accumulated, scored
from .diagnose_vicmap_lines import key
from .notched_surface_results import human_false
from .train_vicmap_junction_folds import OUT, WORK, local_sources, materialize, parent, sha

# Fixed search before local test. A threshold applies to a typed line posterior.
POLICIES = {
    "conservative": dict(add=[0.76, 0.78, 0.78], retain=0.06, limit=4),
    "supported": dict(add=[0.59, 0.65, 0.62], retain=0.12, limit=6),
    "balanced": dict(add=[0.46, 0.57, 0.52], retain=0.18, limit=8),
    "crease-first": dict(add=[0.42, 0.54, 0.49], retain=0.28, limit=10),
    "selective": dict(add=[0.59, 0.65, 0.62], retain=0.30, limit=6),
}
FILL_POLICIES = {
    name: dict(add=thresholds, retain=0, limit=cap, preserveExisting=True)
    for name, thresholds, cap in [
        ("fill-strict", [0.70, 0.74, 0.72], 4),
        ("fill-supported", [0.50, 0.61, 0.58], 5),
        ("fill-balanced", [0.35, 0.48, 0.43], 6),
        ("fill-open", [0.24, 0.39, 0.35], 8),
    ]
}
ARMS = ("swiss", "local", "replay-only", "fieldwork", "replay-only-fill", "fieldwork-fill")


@lru_cache(maxsize=2)
def weights(arm):
    card = json.loads((OUT / "training.json").read_bytes())
    path = OUT / (arm + "-weights.npz")
    if (
        sha(path) != card["weights"][arm]
        or sha(OUT / "fieldwork.json") != card["fieldworkSnapshot"]
    ):
        raise ValueError("Weak label snapshot or checkpoint changed")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def apply_policy(prior, paths, scores, g, family, policy):
    # Preserve the upstream decision to leave a single-plane low roof intact.
    if not len(paths) or (
        not prior and (family in ("low", "low-slope") or policy.get("preserveExisting"))
    ):
        return prior
    return model.draw(prior, paths, scores, g, policy)


def validate(path):
    with np.load(path, allow_pickle=False) as data:
        n = int(data["count"])
        paths = data["paths"][:n]
        x = data["x"][:n]
        g = float(data["g"])
        prior = json.loads(str(data["prior"]))
        family = str(data["family"])
        marks = data["truth"] * g
        kinds = data["kinds"]
        ref = {k: marks[kinds == i].tolist() for i, k in enumerate(model.KINDS, 1)}
    output = {}
    cache = {}

    def score(lines):
        identity = json.dumps([(q["kind"], q["points"]) for q in lines])
        if identity not in cache:
            cache[identity] = accumulated(scored(ref, lines, g).values())
        return cache[identity]

    output["previous"] = score(prior)
    for arm in ("fieldwork", "replay-only"):
        p = model.probabilities(weights(arm), x) if len(x) else np.empty((0, 4))
        for name, policy in (POLICIES | FILL_POLICIES).items():
            metrics = score(apply_policy(prior, paths, p, g, family, policy))
            if path.parent.name == "weak":
                # A partial positive-only drawing can score hits and coverage only.
                metrics = {
                    k: metrics[k] for k in ("marked", "matched", "full", "coveredM", "markedM")
                }
            output[arm + "/" + name] = metrics
    if path.parent.name == "weak":
        output["previous"] = {
            k: output["previous"][k] for k in ("marked", "matched", "full", "coveredM", "markedM")
        }
    return output


def calibration(workers):
    cfg = json.loads((OUT / "training.json").read_bytes())
    groups = {}
    for role in ("tune", "confirm", "weak"):
        files = [WORK / "observations" / role / (uid + ".npz") for uid in cfg["roles"][role]]
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(validate, files, chunksize=2))
        groups[role] = {name: accumulated(row[name] for row in rows) for name in rows[0]}

    def utility(s):
        return 4 * s["matched"] + 1.5 * s["full"] + 0.30 * s["coveredM"] - 1.65 * s["false"]

    name = max(POLICIES, key=lambda k: utility(groups["tune"]["fieldwork/" + k]))

    # Estimate local recall using the control that has never fitted either Fieldwork
    # drawing. Limit extra lines on the complete Swiss validation drawings. Local blank
    # space never counts as a false line. The six signed local roofs do not set thresholds.
    def fill_rank(option):
        v = groups["tune"]["fieldwork/" + option]
        b = groups["tune"]["previous"]
        weak = groups["weak"]["replay-only/" + option]
        extra_false = v["false"] - b["false"]
        within_budget = extra_false <= 0.45 * len(cfg["roles"]["tune"])
        score = (
            3 * v["matched"]
            + 0.20 * v["coveredM"]
            + v["full"]
            - 0.8 * extra_false
            + 1.4 * weak["matched"]
            + 0.12 * weak["coveredM"]
        )
        return (within_budget, score if within_budget else -extra_false, score)

    supplement = max(FILL_POLICIES, key=fill_rank)
    corpus.save(
        OUT / "policy.json",
        dict(
            selected=name,
            policy=POLICIES[name],
            fillSelected=supplement,
            fillPolicy=FILL_POLICIES[supplement],
            tried=POLICIES | FILL_POLICIES,
            fillCriterion="Preserve inherited lines and fill existing graphs only. Maximise survey matches, length and full spans plus recall on the two bypassed Fieldwork roofs using replay-only weights, within 0.45 extra survey false lines per tune roof. See fill_rank.",
            scores=groups,
            criterion="4*matched + 1.5*full + .30*coveredMetres - 1.65*false; selected on the tuning roofs only",
            source=sha(OUT / "training.json"),
        ),
    )
    for group, values in groups.items():
        print(
            group,
            name,
            {k: values[k] for k in ["previous", "fieldwork/" + name, "replay-only/" + name]},
            flush=True,
        )


def freeze(workers):
    _, test = local_sources()
    files = materialize([("test", r) for r in test], workers)
    by_id = {r["id"]: r for r in test}
    result = []
    pools = []
    policies = json.loads((OUT / "policy.json").read_bytes())
    for path in files:
        row = by_id[path.stem]
        with np.load(path, allow_pickle=False) as data:
            n = int(data["count"])
            paths = data["paths"][:n]
            x = data["x"][:n]
            g = float(data["g"])
            prior = json.loads(str(data["prior"]))
            family = str(data["family"])
            old = data["oldpaths"]
            if len(data["truth"]) or n != len(data["paths"]):
                raise ValueError("A test proposal contains an annotation")
        for arm in ("fieldwork", "replay-only"):
            probs = model.probabilities(weights(arm), x) if len(x) else np.empty((0, 4))
            for suffix, policy in (("", policies["policy"]), ("-fill", policies["fillPolicy"])):
                lines = apply_policy(prior, paths, probs, g, family, policy)
                if suffix and lines[: len(prior)] != prior:
                    raise ValueError("The fill-only policy modified an inherited line")
                result.append(
                    dict(
                        id=row["id"],
                        arm=arm + suffix,
                        chip=row["chipSha256"],
                        eave=corpus.digest(json.dumps(row["rings"]).encode()),
                        lines=lines,
                    )
                )
        # Keep the full earlier pool as well as every new possibility in the geometric ceiling.
        # Accepted points may have been rounded at the legacy publication boundary.
        union = {key(p): np.asarray(p).round(6).tolist() for p in [*old, *paths]}
        pools.append(
            dict(
                id=row["id"],
                oldCount=len(old),
                newCount=len(paths) - len(prior),
                paths=list(union.values()),
            )
        )
    corpus.jsonl(OUT / "drawings.jsonl", result)
    corpus.jsonl(WORK / "held-out-proposals.jsonl", pools)
    corpus.save(
        OUT / "seal.json",
        dict(
            parent=sha(parent("freeze.json")),
            policy=sha(OUT / "policy.json"),
            training=sha(OUT / "training.json"),
            drawings=sha(OUT / "drawings.jsonl"),
            proposals=sha(WORK / "held-out-proposals.jsonl"),
            test=[r["id"] for r in test],
        ),
    )


def coverage_audit(uid, truth, drawn, paths, g):
    matched, used = {}, set()
    for kind in model.KINDS:
        ids = [i for i, q in enumerate(truth) if q["kind"] == kind]
        lines = [q for q in drawn if q["kind"] == kind]
        for i, j in line_match_pairs(
            [(truth[k]["points"] * g).tolist() for k in ids],
            [(np.asarray(q["points"]) * g).tolist() for q in lines],
        ):
            matched[ids[i]] = "drawn correctly"
            used.add(key(lines[j]["points"]))
    missing = [i for i in range(len(truth)) if i not in matched]
    if missing:
        avail = {key(p): p for p in paths if key(p) not in used}
        keys = list(avail)
        options = [(np.asarray(p) * g).tolist() for p in avail.values()]
        accepted = {key(q["points"]) for q in drawn}
        for i, j in line_match_pairs([(truth[k]["points"] * g).tolist() for k in missing], options):
            matched[missing[i]] = (
                "drawn with different type" if keys[j] in accepted else "candidate skipped"
            )
    return [
        dict(
            id=uid, mark=i, kind=q["kind"], state=matched.get(i, "no remaining matching candidate")
        )
        for i, q in enumerate(truth)
    ]


def judge():
    seal = json.loads((OUT / "seal.json").read_bytes())
    _, test = local_sources()
    for keyname, path in [
        ("policy", OUT / "policy.json"),
        ("training", OUT / "training.json"),
        ("drawings", OUT / "drawings.jsonl"),
        ("proposals", WORK / "held-out-proposals.jsonl"),
        ("parent", parent("freeze.json")),
    ]:
        if sha(path) != seal[keyname]:
            raise ValueError("Broken prediction seal: " + keyname)
    if set(seal["test"]) != {r["id"] for r in test}:
        raise ValueError("Different evaluation roofs")
    refs = {r["id"]: r for r in corpus.records(parent("held-out-human-marks.jsonl"))}
    predictions = {
        (r["arm"], r["id"]): r
        for r in [
            *corpus.records(parent("drawings.jsonl")),
            *corpus.records(OUT / "drawings.jsonl"),
        ]
    }
    pools = {r["id"]: r for r in corpus.records(WORK / "held-out-proposals.jsonl")}
    result = []
    audit = []
    for row in test:
        uid = row["id"]
        r = refs[uid]
        g = row["g"]
        scene = corpus.frame(row["scene"], r["sourceModelSignature"], r["image"]["sha256"])
        truth = [
            dict(kind=q["kind"], points=corpus.world(q["points"], scene) - row["bounds"][:2])
            for q in r["internalLines"]
        ]
        refs_m = {
            k: [(q["points"] * g).tolist() for q in truth if q["kind"] == k] for k in model.KINDS
        }
        for arm in ARMS:
            frozen = predictions[arm, uid]
            drawn = frozen["lines"]
            if frozen["chip"] != row["chipSha256"]:
                raise ValueError("Drawing and reference use different crops")
            metrics = scored(refs_m, drawn, g)
            for k, m in metrics.items():
                false = human_false(
                    refs_m, [q for q in drawn if q["kind"] == k], g, r["foldsComplete"]
                )
                result.append(
                    dict(
                        id=uid,
                        arm=arm,
                        kind=k,
                        complete=r["foldsComplete"],
                        **{n: v for n, v in m.items() if n not in ("false", "unsupportedM")},
                        **false,
                    )
                )
            if arm == "fieldwork-fill":
                audit += coverage_audit(uid, truth, drawn, pools[uid]["paths"], g)
    with (OUT / "per-roof.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    totals = {
        arm: {
            kind: accumulated(
                [
                    {k: v for k, v in r.items() if k not in ("id", "arm", "kind", "complete")}
                    for r in result
                    if r["arm"] == arm and kind in ("all", r["kind"])
                ]
            )
            for kind in ("all", *model.KINDS)
        }
        for arm in ARMS
    }
    archived = json.loads(parent("scores.json").read_bytes())
    if any(totals[a] != archived[a] for a in ("swiss", "local")):
        raise ValueError("Different benchmark from the archived Swiss comparison")
    previous = {
        (q["id"], q["mark"]): q["reason"]
        for q in json.loads(parent("miss-audit.json").read_bytes())["records"]
    }
    for r in audit:
        r["previous"] = previous.get((r["id"], r["mark"]), "drawn correctly")
    corpus.save(
        OUT / "candidate-audit.json",
        dict(
            arm="fieldwork-fill",
            counts=dict(Counter(q["state"] for q in audit)),
            original65=dict(
                Counter(
                    q["state"] for q in audit if q["previous"] == "no remaining matching candidate"
                )
            ),
            perRoof=[
                {k: v for k, v in q.items() if k != "paths"} | {"totalUnique": len(q["paths"])}
                for q in pools.values()
            ],
            records=audit,
        ),
    )
    corpus.save(OUT / "scores.json", totals)
    print({k: v["all"] for k, v in totals.items()}, flush=True)
    print(json.loads((OUT / "candidate-audit.json").read_bytes())["original65"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["calibrate", "freeze", "judge", "all"])
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.mode in ("all", "calibrate"):
        calibration(args.workers)
    if args.mode in ("all", "freeze"):
        freeze(args.workers)
    if args.mode in ("all", "judge"):
        judge()
