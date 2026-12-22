"""Select a fixed operating point by region and compare it once on unseen roof geometry."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from sklearn.metrics import average_precision_score

from .. import roof_valley_weights as model
from ..scene_training import atomic_json
from . import edit_valley_weights as edit
from . import evaluate_fold_junctions as prior
from . import reserve_weight_roofs as fresh
from .prepare_parallel_folds import compressed
from .score_parallel_folds import scored

CUTS = (
    0.15,
    0.23,
    0.3,
    0.4,
    0.5,
    0.6,
    0.68,
    0.75,
    0.80,
    0.85,
    0.89,
    0.92,
    0.95,
    0.97,
    0.985,
    0.995,
    1.01,
)
METRICS = ("reference", "matched", "missed", "false", "unsupported", "continuousM", "lengthM")
TIERS = ("automatic", "review")
NAMES = ("baseline", "parentWeights", "uneditedOutput", "photoWeights", "editedWeights")


def read_case(path):
    with np.load(path, allow_pickle=False) as a:
        ctx = json.loads(str(a["context"]))
        for tier in TIERS:
            ctx["neighbours"][tier] = {
                int(i): (near, [(j, np.array(q)) for j, q in options], isolated)
                for i, (near, options, isolated) in ctx["neighbours"][tier].items()
            }
        return ctx, {k: a[k] for k in ("h", "x", "z", "raw", "p", "y")}


def old_weights(fitted):
    parent = model.specialist.checkpoint()[0]
    return {
        **fitted,
        "w2": parent["w2"],
        "b2": parent["b2"],
        "photo_w": np.zeros_like(fitted["photo_w"]),
        "height_w": np.zeros_like(fitted["height_w"]),
    }


def measure(ctx, lines):
    if ctx.get("human"):
        roof = Polygon(ctx["roof"], ctx["holes"])
        result = scored(ctx["refs"], lines, roof, ctx["g"], ctx["complete"], None, {})
        vals = {}
        for k, (m, _) in result.items():
            vals[k] = dict(
                reference=m["marked"],
                matched=m["matched"],
                missed=m["missed"],
                false=m["wrong"],
                unsupported=m["unconfirmed"],
                continuousM=m["coveredM"],
            )
            pp = [q["points"] for q in lines if q["kind"] == k]
            tr = (np.asarray(ctx["refs"][k]) * ctx["g"]).tolist()
            drawn = (np.asarray(pp) * ctx["g"]).tolist()
            vals[k]["lengthM"] = sum(
                prior.coverage([tr[i]], [drawn[j]])["human"]["matchedM"]
                for i, j in prior.scoring.line_match_pairs(tr, drawn)
            )
        vals["closeRidgePairs"] = len(prior.ridge_pairs(lines, ctx["refs"], ctx["g"]))
        return vals

    def classify(points):
        if ctx["complete"]:
            return np.zeros(len(points), int)
        return np.array([ctx["labels"][edit.data_key(q)] for q in points], int)

    return prior.measure(ctx["refs"], lines, ctx["g"], classify)


def draw(ctx, data, probs, tier, policy):
    return model.proposals(
        ctx["tiers"][tier],
        data["raw"],
        data["p"],
        probs,
        data["z"],
        ctx["g"],
        policy,
        image=data["x"],
        matches=ctx["neighbours"][tier],
    )


def policies(tier, mode, approved):
    limit = 1 if tier == "automatic" else 3
    if approved is None:
        return [
            dict(add=1.01, relabel=1.01, limit=limit, complete=c, retain=r)
            for c in (0.025, 0.07, 0.15, 0.30, 0.50, 0.75, 1.01)
            for r in (0, 0.003, 0.01, 0.025, 0.06, 0.12)
        ]
    # Compare a network-only threshold and one requiring independent geometry.
    base = approved[mode][tier]
    return [
        {
            **base,
            "add": a,
            "relabel": b,
            "cornerCheck": guard and mode == "photo",
            "surveyCheck": guard and mode == "survey",
        }
        for guard in (False, True)
        for c in CUTS
        for a, b in ((c, 1.01), (c, max(0.85, c)), (1.01, c))
    ]


def view(result):
    return np.array([[result[k][f] for f in METRICS] for k in prior.cases.KINDS])


@cache
def weights():
    return model.load_weights(edit.PATH.read_bytes())


def edits_key(drawing):
    return tuple(
        (
            e["method"],
            (e["after"] or e["before"])["id"],
            None if e["after"] is None else edit.data_key(e["after"]["points"]),
        )
        for e in drawing["valleyWeightEdits"]
    )


def calibrate_case(path, approved):
    ctx, data = read_case(path)
    mode = "survey" if path.parent.name == "height-validation" else "photo"
    score = model.probabilities(data["h"], data["x"], data["z"], weights())
    diffs = {}
    for tier in TIERS:
        base = ctx["tiers"][tier]
        baseline = view(measure(ctx, base["lines"]))
        by_edits = {(): np.zeros_like(baseline)}
        values = []
        for policy in policies(tier, mode, approved):
            out = draw(ctx, data, score, tier, policy)
            key = edits_key(out)
            if key not in by_edits:
                by_edits[key] = view(measure(ctx, out["lines"])) - baseline
            values.append(by_edits[key])
        diffs[tier] = np.array(values)
    return mode, ctx["region"], ctx["id"], diffs


def selection_round(paths, workers, approved):
    fixed = prior.read(edit.FIT)
    training = set(map(tuple, fixed["ids"]))
    validation = set()
    counts = Counter()
    totals = defaultdict(lambda: defaultdict(dict))
    with ProcessPoolExecutor(workers) as pool:
        for mode, region, uid, deltas in pool.map(
            partial(calibrate_case, approved=approved), paths, chunksize=3
        ):
            coordinate = (region, uid)
            if coordinate in validation or coordinate in training:
                raise ValueError("Roof crossed a training or validation split")
            validation.add(coordinate)
            counts[(mode, region)] += 1
            for tier, v in deltas.items():
                totals[mode][tier][region] = totals[mode][tier].get(region, 0) + v
    output = {}
    comparisons = {}
    for mode in totals:
        output[mode] = {}
        comparisons[mode] = {}
        for tier, regions in totals[mode].items():
            opts = policies(tier, mode, approved)
            trials = []
            for j, cut in enumerate(opts):
                d = {r: a[j] for r, a in regions.items()}
                metrics = sum(d.values())
                # Limits apply independently in each validation geography. Existing
                # ridges and hips must retain their matches. Review admits at most
                # one additional verified false per three recovered valleys.
                ok = True
                for r, delta in d.items():
                    val = delta[2]
                    gain = val[1]
                    wrong = delta[:, 3].sum()
                    ok &= bool(
                        gain >= 0
                        and min(delta[:2, 1]) >= 0
                        and min(delta[:, 5]) >= -0.01
                        and wrong <= max(0, (0 if tier == "automatic" else 1 / 3) * gain) + 1e-9
                        and val[4] <= counts[(mode, r)] * (0.2 if tier == "automatic" else 0.65)
                    )
                rank = (
                    metrics[2, 1],
                    metrics[2, 5],
                    -metrics[:, 3].sum(),
                    -metrics[2, 4],
                    cut["add"] + cut["relabel"] + cut.get("complete", 0) - cut.get("retain", 0),
                )
                trials.append(
                    dict(
                        ok=ok,
                        policy=cut,
                        rank=list(rank),
                        delta={r: v.tolist() for r, v in d.items()},
                    )
                )
            eligible = [t for t in trials if t["ok"]]
            best = max(eligible, key=lambda t: t["rank"])
            output[mode][tier] = best["policy"]
            comparisons[mode][tier] = trials
            print(mode, tier, best["policy"], best["rank"], flush=True)
    return output, comparisons, sorted(validation), {"/".join(k): n for k, n in counts.items()}


def select(paths, workers):
    edit.WORK.mkdir(parents=True, exist_ok=True)
    prior_policy, first, _, _ = selection_round(paths, workers, None)
    output, second, validation, counts = selection_round(paths, workers, prior_policy)
    comparisons = dict(existing=first, additional=second)
    atomic_json(edit.WORK / "validation-grid.json", comparisons)
    atomic_json(
        edit.CHOSEN,
        dict(
            policies=output,
            weights=model.file_hash(edit.PATH),
            fit=model.file_hash(edit.FIT),
            validation=sorted(validation),
            counts=counts,
            grid=model.file_hash(edit.WORK / "validation-grid.json"),
        ),
    )


def freeze():
    fitted = prior.read(edit.FIT)
    choice = prior.read(edit.CHOSEN)
    sha = model.file_hash(edit.PATH)
    if (
        sha != fitted["weights"]
        or sha != choice["weights"]
        or choice["fit"] != model.file_hash(edit.FIT)
    ):
        raise ValueError("Weights changed after calibration")
    unseen = set(("Christchurch", i) for i in fresh.roster()[1])
    if unseen.intersection(map(tuple, fitted["ids"])) or unseen.intersection(
        map(tuple, choice["validation"])
    ):
        raise ValueError("Training or validation overlap")
    target = model.REGISTRATION.with_name(model.VERSION + "-" + sha[:16] + ".npz")
    card = dict(
        version=model.VERSION,
        parent=model.file_hash(model.parent.REGISTRATION),
        baseHead=model.specialist.checkpoint()[1],
        cnn=model.file_hash(model.direct.REGISTRATION),
        encoder=model.file_hash(model.encoder.REGISTRATION),
        inference=model.file_hash(model.__file__),
        trainer=model.file_hash(edit.__file__),
        scoring=model.file_hash(__file__),
        weightsFile=target.name,
        sha256=sha,
        policies=choice["policies"],
        photoFeatures=model.PHOTO,
        heightFeatures=model.HEIGHT,
        fit=choice["fit"],
        calibration=model.file_hash(edit.CHOSEN),
        roster=model.file_hash(fresh.MANIFEST),
        earlier=model.file_hash(fresh.EARLY),
        judge=model.file_hash(prior.check.survey.__file__),
        verificationCommit=prior.later.COMMIT,
        releaseRule="Automatic promotion requires more matched valleys, no net confirmed false increase, no loss of continuous length or matched ridges and hips, and no new close ridge pairs on each survey panel. Signed local marks must retain coverage and matches with no extra confirmed false. The review tier requires positive coverage and at most one extra confirmed false per three recovered valleys on each survey panel. Otherwise retain opt-in comparison status.",
    )
    card = json.loads(json.dumps(card))
    if model.REGISTRATION.exists() and prior.read(model.REGISTRATION) != card:
        raise ValueError("Frozen release changed")
    if not target.exists():
        target.write_bytes(edit.PATH.read_bytes())
    if model.file_hash(target) != sha:
        raise ValueError("Registered weight file has changed")
    atomic_json(model.REGISTRATION, card)
    print("Frozen", model.file_hash(model.REGISTRATION), flush=True)


def drawing_hash(lines):
    drawing = [[r["id"], r["kind"], r["points"]] for r in lines]
    return hashlib.sha256(json.dumps(drawing, separators=(",", ":")).encode()).hexdigest()


def lock_case(task):
    """Build both drawings with the earlier flight before touching either judge."""
    cv2.setNumThreads(1)
    split, uid = task
    loader, early = (
        (fresh.inputs, fresh.EARLY)
        if split == "test"
        else (edit.inputs, prior.sources("unseen")[0])
    )
    im, roof, g, bounds, original = loader(uid, original=True)
    xyz = prior.raw.points(uid, bounds, g, register=early)
    initial = model.parent.parent.parent.parent.predict(
        im, roof, g, prior.cases.surface("older", bounds, roof, g)
    )
    points = model.parent.parent.parent.apply(initial, roof, g, xyz, im)
    spans = model.parent.parent.apply(im, roof, g, points, xyz)
    before = model.parent.apply(im, roof, g, spans, xyz, original)
    after = model.apply(im, roof, g, before, xyz)
    return (
        split,
        uid,
        {
            version: {t: drawing_hash(layer["lines"]) for t, layer in edit.slim(v).items()}
            for version, v in (("baseline", before), ("editedWeights", after))
        },
    )


def lock(workers):
    card, _ = model.release_weights(model.REGISTRATION)
    if card["roster"] != model.file_hash(fresh.MANIFEST) or card["earlier"] != model.file_hash(
        fresh.EARLY
    ):
        raise ValueError("Frozen imagery or earlier flight changed")
    jobs = [("test", uid) for uid in fresh.roster()[1]]
    jobs += [("replay", r["id"]) for r in prior.study_rows(True) if r["split"] == "unseen"]
    sealed = dict(model=model.file_hash(model.REGISTRATION), test={}, replay={})
    with ProcessPoolExecutor(workers) as pool:
        for split, uid, hashes in pool.map(lock_case, jobs):
            sealed[split][uid] = hashes
    if edit.SEALED.exists() and sealed != prior.read(edit.SEALED):
        raise ValueError("Frozen output changed")
    edit.SEALED.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(edit.SEALED, sealed)
    print("Sealed both layers for", len(jobs), "roofs", flush=True)


@cache
def sealed():
    return prior.read(edit.SEALED)


def compare(path):
    ctx, data = read_case(path)
    model_card, final = model.release_weights(model.REGISTRATION)
    photo = path.parent.name in ("photo-validation-cases", "human")
    policy = model_card["policies"]["photo" if photo else "survey"]
    rows = {}
    labels = {}
    original = model.specialist.checkpoint()[0]
    split = path.parent.name
    for version, w, h in (
        ("parentWeights", old_weights(final), data["z"]),
        ("uneditedOutput", dict(final, w2=original["w2"], b2=original["b2"]), data["z"]),
        ("photoWeights", final, np.zeros_like(data["z"])),
        ("editedWeights", final, data["z"]),
    ):
        probs = model.probabilities(data["h"], data["x"], h, w)
        valid = data["y"] >= 0
        labels[version] = probs[valid].tolist()
        for tier in TIERS:
            r = rows.setdefault(tier, {})
            if "baseline" not in r:
                r["baseline"] = measure(ctx, ctx["tiers"][tier]["lines"])
            new = draw(ctx, data, probs, tier, policy[tier])
            r[version] = measure(ctx, new["lines"]) if new["valleyWeightEdits"] else r["baseline"]
            if version == "editedWeights":
                r["edits"] = new["valleyWeightEdits"]
                if split in ("test", "replay"):
                    expected = sealed()[split][ctx["id"]]
                    if expected["baseline"][tier] != drawing_hash(
                        ctx["tiers"][tier]["lines"]
                    ) or expected[version][tier] != drawing_hash(new["lines"]):
                        raise ValueError("Scored drawing differs from the live blind prediction")
                old_pairs = prior.ridge_pairs(ctx["tiers"][tier]["lines"], ctx["refs"], ctx["g"])
                new_pairs = prior.ridge_pairs(new["lines"], ctx["refs"], ctx["g"])
                r["newCloseRidgePairs"] = len(set(new_pairs) - set(old_pairs))
    return (
        dict(id=ctx["id"], area=ctx["area"], region=ctx["region"], split=path.parent.name, **rows),
        data["y"][data["y"] >= 0].tolist(),
        labels,
    )


def summarize(rows):
    result = {}
    for tier in TIERS:
        r = {}
        for version in NAMES:
            grouped = [p[tier][version] for p in rows]
            r[version] = {
                k: {f: round(sum(v[k][f] for v in grouped), 5) for f in METRICS}
                for k in prior.cases.KINDS
            }
            r[version]["closeRidgePairs"] = sum(p["closeRidgePairs"] for p in grouped)
        r["changed"] = sum(bool(p[tier]["edits"]) for p in rows)
        r["actions"] = dict(Counter(e["method"] for p in rows for e in p[tier]["edits"]))
        r["newCloseRidgePairs"] = sum(p[tier]["newCloseRidgePairs"] for p in rows)
        result[tier] = r
    return dict(roofs=len(rows), areas=len({p["area"] for p in rows}), **result)


def human():
    from .. import scene_roof_network as scenes
    from ..evaluate_valleys import human_cases

    baseline = {
        r["humanEdit"]: r for r in prior.read(prior.OUT / "mooroolbark-human-edits.json")["perRoof"]
    }
    for record, scene, obj, labels, complete, photo in human_cases(Path("data")):
        m, g = scenes.grid(scene)
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        uid = obj["id"]
        v21 = model.parent.parent.parent.predict(photo, roof, g)
        ref = {
            k: [(np.c_[p, [1, 1]] @ m).tolist() for kind, p in labels if kind == k]
            for k in prior.cases.KINDS
        }
        ident = baseline[record["reviewSha256"]]
        if scene["image_sha256"] != ident["source"] or complete != ident["complete"]:
            raise ValueError("Human record changed")
        data = edit.example(
            photo,
            roof,
            g,
            ref,
            None,
            base=v21,
            complete=complete,
            meta=dict(
                id=uid,
                region="Mooroolbark",
                area=scene["id"],
                human=True,
                roof=list(roof.exterior.coords),
                holes=[list(p.coords) for p in roof.interiors],
                address=ident["address"],
                signed=record["reviewSha256"],
            ),
        )
        # Partial human marks do not classify unmatched photo candidates.
        if not complete:
            data["y"][data["y"] == 0] = -1
        edit.save(edit.output("human", uid), **data)


def evaluate(workers):
    freeze()
    card, _ = model.release_weights(model.REGISTRATION)
    check = prior.read(fresh.LATE)
    if (
        check["commit"] != card["verificationCommit"]
        or check["reservation"] != card["roster"]
        or sealed()["model"] != model.file_hash(model.REGISTRATION)
    ):
        raise ValueError("Independent verification survey or model changed")
    human()
    selected = {"fresh": "test", "replay96": "replay", "signedMooroolbark": "human"}
    edit.REPORT.mkdir(parents=True, exist_ok=True)
    sets = {}
    records = []
    for group, split in selected.items():
        paths = sorted((edit.prefix() / split).glob("*.npz"))
        expected = {"fresh": fresh.SIZE, "replay96": 96, "signedMooroolbark": 6}[group]
        if len(paths) != expected:
            raise ValueError(f"Expected {expected} {group} roofs")
        panels = []
        targets = []
        prob = defaultdict(list)
        with ProcessPoolExecutor(workers) as pool:
            for r, y, p in pool.map(compare, paths, chunksize=2):
                panels.append(r)
                targets.extend(y)
                for name, scores in p.items():
                    prob[name].extend(scores)
        sets[group] = summarize(panels)
        if group == "replay96":
            archive = prior.read(prior.SCORES)["sets"]["unseen"]["dense"]
            for tier in TIERS:
                for kind in prior.cases.KINDS:
                    base = sets[group][tier]["baseline"][kind]
                    for field, v in base.items():
                        if abs(v - archive[tier]["after"][kind][field]) > 0.0001:
                            raise ValueError(f"Archived {tier} {kind} {field} drifted")
        if group == "signedMooroolbark":
            archive = prior.read(prior.OUT / "mooroolbark-human-edits.json")["review"]
            for kind in prior.cases.KINDS:
                base = sets[group]["review"]["baseline"][kind]
                for f, key in (
                    ("missed", "missed"),
                    ("matched", "matched"),
                    ("false", "wrong"),
                    ("continuousM", "coveredM"),
                    ("unsupported", "unconfirmed"),
                ):
                    if abs(base[f] - archive[kind]["after"][key]) > 0.0001:
                        raise ValueError(f"Signed historical {kind} {f} changed")
        if group != "signedMooroolbark":
            sets[group]["candidateAveragePrecision"] = {
                k: float(average_precision_score(targets, v)) for k, v in prob.items()
            }
            sets[group]["labelledCandidates"] = len(targets)
            sets[group]["positiveCandidates"] = sum(targets)
        records.extend(panels)
    ledger = edit.REPORT / "per-roof.json.gz"
    compressed(ledger, records)
    atomic_json(
        edit.REPORT / "scores.json",
        dict(
            model=model.file_hash(model.REGISTRATION),
            weights=model.file_hash(edit.PATH),
            verification=model.file_hash(fresh.LATE),
            sealedDrawings=model.file_hash(edit.SEALED),
            ledger=model.file_hash(ledger),
            sets=sets,
        ),
    )
    print(edit.REPORT / "scores.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "freeze", "lock", "evaluate"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.stage == "select":
        paths = [
            p
            for sp in ("photo-validation-cases", "height-validation")
            for p in sorted((edit.prefix() / sp).glob("*.npz"))
        ]
        if len(list((edit.prefix() / "height-validation").glob("*.npz"))) != 72 or len(
            list((edit.prefix() / "validation").glob("*.npz"))
        ) != len(edit.jobs("validation")):
            raise ValueError("Incomplete validation")
        select(paths, args.workers)
    elif args.stage == "freeze":
        freeze()
    elif args.stage == "lock":
        lock(args.workers)
    else:
        evaluate(args.workers)
