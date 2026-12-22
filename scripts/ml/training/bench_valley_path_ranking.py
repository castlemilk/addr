"""Train a roof-level valley ranker and compare frozen choices at the same inspection workload."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .. import eave_valley_paths as prior
from .. import valley_path_ranking as ranker
from . import fit_eave_valley_paths as paths
from .audit_raised_valleys import ARCHIVE, REPORT, WORK
from .drainage_roof_samples import photographs
from .fit_drainage_seams import fit_tree
from .score_drainage_seams import inputs, refs, summary
from .score_stepped_roofs import shell, stats
from .small_eave_returns import digest, read, write
from .swiss_valley_labels import classify
from .train_stepped_roof import table

OUT = REPORT / "path-ranking"
EXTRA = Path(".run/valley-path-ranking")
FIT = ("fit", "rankfit")
FRESH = ("luzern", "schaffhausen")
REPLAY = ("replay84", "burgdorf", "spiez", "fribourg", "winterthur", "aarau")


def cache(split, uid):
    return EXTRA / split / (uid + ".npz")


@lru_cache(maxsize=4)
def triangles(tile):
    source = read(REPORT / "sources.json")[tile]
    folder = Path(source["folder"])
    file = folder / (tile + ".roofs.json")
    receipt = read(folder / "survey-partitions.json")
    assert (
        receipt["source"] == source["survey"]["sha256"]
        and digest(file) == receipt["partitions"][tile]
    )
    return dict(read(file))


def features(job):
    split, row, seal, answer = job
    cv2.setNumThreads(1)
    uid = row["id"]
    folder = WORK / split
    g = row["g"]
    base = paths.load(split, uid, {"features": {uid: seal}})
    im, views = photographs(ARCHIVE / "confirmation" if split == "replay84" else folder, row)
    bound = read(folder / "graphs" / (uid + ".json"))
    roof = shell(bound)
    pp = base["paths"] * 2
    rank_paths = pp
    supervised = {}
    if answer is not None:
        if split not in FIT:
            raise ValueError("Only training roofs may supply auxiliary heights")
        rng = np.random.default_rng(int(row["photo"][:12], 16))
        seams = answer["seams"]
        extra = []
        for y in (0, 1, 2):
            subset = [(q, z) for q, z in seams if z == y]
            extra.extend(
                subset[i] for i in rng.choice(len(subset), min(16, len(subset)), replace=False)
            )
        if extra:
            rank_paths = np.concatenate([pp, np.asarray([q for q, _ in extra])])
        world = (pp - np.asarray(answer["pixelOrigin"])) * [g, -g]
        classes = (
            classify(world, np.asarray(triangles(row["tile"])[uid]))
            if len(pp)
            else np.empty(0, int)
        )
        supervised = dict(
            quality=paths.training_targets(base["paths"], answer["valleys"], base["baseline"], g),
            roles=np.r_[classes, np.asarray([y for _, y in extra], int)],
        )
    features = (
        ranker.context(im, roof, g, rank_paths, views=views)
        if len(rank_paths)
        else np.empty((0, 0), np.float32)
    )
    file = cache(split, uid)
    file.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(file, context=features[: len(pp)], aux=features[len(pp) :], **supervised)
    return uid, digest(file)


def prepare(split):
    rows = inputs(split)
    src = paths.OUT / (split + "-inputs.json")
    frozen = read(src)
    answers = refs(split) if split in FIT else {}
    jobs = [(split, r, frozen["features"][r["id"]], answers.get(r["id"])) for r in rows]
    engine = digest(Path(ranker.__file__))
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = dict(pool.map(features, jobs, chunksize=2))
    assert engine == digest(Path(ranker.__file__))
    write(
        OUT / (split + "-features.json"), dict(engine=engine, parent=digest(src), features=result)
    )


def data(split):
    src = paths.OUT / (split + "-inputs.json")
    old = read(src)
    manifest = read(OUT / (split + "-features.json"))
    assert manifest["parent"] == digest(src) and manifest["engine"] == digest(Path(ranker.__file__))
    for r in inputs(split):
        uid = r["id"]
        f = cache(split, uid)
        assert digest(f) == manifest["features"][uid]
        a = paths.load(split, uid, old)
        with np.load(f, allow_pickle=False) as d:
            yield r, a, {k: d[k] for k in d.files}


def interior_validation(uid):
    return (
        int.from_bytes(hashlib.sha256(("rank-validation/" + uid).encode()).digest()[:4], "big") % 6
        == 0
    )


def fit_head(x, y, w, depth):
    design = np.concatenate(x)
    target = np.concatenate(y).astype(int)
    weights = np.concatenate(w)
    for k in (0, 1):
        group = target == k
        weights[group] *= len(weights) / (2 * weights[group].sum())
    fitted = fit_tree(design, target, 1, weights, depth=depth)
    return table(fitted, design, depth), {"examples": len(target), "positive": int(target.sum())}


def train():
    sets = {k: ([], [], []) for k in ("location", "physics", "compare")}
    ids = set()
    reserved = set()

    def add(head, x, y, w):
        for col, val in zip(sets[head], (x, y, w), strict=True):
            col.append(val)

    for split in FIT:
        for row, old, d in data(split):
            uid = row["id"]
            if interior_validation(uid):
                reserved.add(uid)
                continue
            ids.add(uid)
            context = d["context"]
            more = d["aux"]
            ex = (
                np.concatenate([v for v in (context, more) if len(v)])
                if len(context) + len(more)
                else []
            )
            role = d["roles"]
            reliable = role >= 0
            if reliable.any():
                add(
                    "physics",
                    ex[reliable],
                    role[reliable] == 1,
                    np.full(reliable.sum(), 1 / np.sqrt(reliable.sum())),
                )
            if not len(context):
                continue
            x = np.column_stack([old["x"], context])
            y = d["quality"]
            pos = np.flatnonzero(y > 0)
            neg = np.flatnonzero(y == 0)
            weights = np.full(len(y), 1 / np.sqrt(len(y)))
            if len(pos):
                weights[pos] *= 0.8 + y[pos]
                weights[neg] *= 1.5
            add("location", x, y > 0, weights)
            if not len(pos) or not len(neg):
                continue
            rng = np.random.default_rng(int(row["photo"][:12], 16))
            pairs = []
            for i in rng.choice(pos, min(len(pos), 10), replace=False):
                near = neg[old["anchors"][neg] == old["anchors"][i]]
                rival = np.unique(
                    np.r_[rng.choice(neg, min(18, len(neg)), replace=False), near[:12]]
                )
                pairs.extend((i, j) for j in rival)
            a, b = np.asarray(pairs).T
            dx = x[a] - x[b]
            count = len(a)
            add(
                "compare",
                np.vstack([dx, -dx]),
                np.r_[np.ones(count), np.zeros(count)],
                np.full(2 * count, 1 / np.sqrt(count)),
            )
    tables = {}
    totals = {}
    for k, pack in sets.items():
        h, totals[k] = fit_head(*pack, depth=4 if k == "location" else 3)
        tables.update({k + "_" + n: v for n, v in h.items()})
    np.savez_compressed(ranker.WEIGHTS, **tables)
    write(
        OUT / "training.json",
        dict(
            fittedRoofs=len(ids),
            internalValidationRoofs=len(reserved),
            sets=totals,
            weights=digest(ranker.WEIGHTS),
            fittedIds=sorted(ids),
            internalValidationIds=sorted(reserved),
        ),
    )


def score_components(split):
    weights = digest(ranker.WEIGHTS)
    assert weights == read(OUT / "training.json")["weights"]
    with np.load(ranker.WEIGHTS, allow_pickle=False) as z:
        heads = {
            s: {n.removeprefix(s + "_"): z[n] for n in z.files if n.startswith(s + "_")}
            for s in ("location", "physics", "compare")
        }
    with np.load(prior.WEIGHTS, allow_pickle=False) as z:
        incumbent = dict(z)
    out = {}
    for r, old, ext in data(split):
        if split in FIT and not interior_validation(r["id"]):
            continue
        before = prior.rank(old["x"], incumbent)
        scores = (
            ranker.components(old["x"], ext["context"], before, heads)
            if len(before)
            else np.empty((0, 4))
        )
        opts = [
            dict(points=p.tolist(), anchor=int(a))
            for p, a in zip(old["paths"], old["anchors"], strict=True)
        ]
        out[r["id"]] = dict(
            parts=scores.tolist(),
            options=opts,
            baseline=old["baseline"].tolist(),
            g=r["g"],
            tile=r["tile"],
        )
    write(EXTRA / (split + "-components.json"), out)
    write(
        OUT / (split + "-components-seal.json"),
        dict(
            weights=weights,
            features=digest(OUT / (split + "-features.json")),
            predictions=digest(EXTRA / (split + "-components.json")),
        ),
    )


def components(split):
    f = EXTRA / (split + "-components.json")
    seal = read(OUT / (split + "-components-seal.json"))
    assert (
        seal["weights"] == digest(ranker.WEIGHTS)
        and seal["features"] == digest(OUT / (split + "-features.json"))
        and seal["predictions"] == digest(f)
    )
    return read(f)


def ranked(d, blend):
    parts = np.asarray(d["parts"])
    if not len(parts):
        return np.empty(0)
    return parts[:, 0] if blend == (1, 0, 0, 0) else ranker.combine(parts, blend)


def top_budget(scores, fraction):
    priority = sorted(
        ((s.max(), uid, int(np.argmax(s))) for uid, s in scores.items() if len(s)), reverse=True
    )
    return {uid: [j] for _, uid, j in priority[: round(len(scores) * fraction)]}


def chosen(d, scores, t):
    return prior.selected(d["options"], scores, t, 2 * d["g"])


def compare(split, drawings, decisions):
    answers = refs(split)
    rows = []
    for uid, d in drawings.items():
        if uid not in decisions:
            continue
        truth = answers[uid]["valleys"]
        g = d["g"]
        rows.append(
            dict(
                id=uid,
                surveyGroup=answers[uid].get("group"),
                **{
                    k: stats(truth, d["baseline"] + [d["options"][j]["points"] for j in indices], g)
                    for k, indices in decisions[uid].items()
                },
            )
        )
    return rows


def candidate_blends():
    # A single choice is made across pooled within-training validation roofs
    # and geographically separate calibration tiles.
    options = [(1.0, 0, 0, 0)]
    for absolute in (0.25, 0.50, 0.75):
        for phy in (0, 0.15, 0.30):
            for pair in (0, 0.15, 0.30):
                prior_w = 1 - absolute - phy - pair
                if prior_w >= -0.0001:
                    options.append((max(0, prior_w), absolute, phy, pair))
    return options


def calibrate():
    dev = {}
    # The incumbent path model was fitted on the original 'fit' buildings.
    # Only newer reserved roofs and separate calibration tiles can guide a
    # head-to-head comparison of the complete incumbent and challenger.
    for name in ("rankfit", "calibrate"):
        records = components(name)
        answers = refs(name)
        for uid, d in records.items():
            dev[uid] = (d, answers[uid]["valleys"], "calibrate" if name == "calibrate" else "inner")
    before = {uid: stats(t, d["baseline"], d["g"]) for uid, (d, t, _) in dev.items()}
    memo = {}

    def delta(uid, j):
        key = (uid, j)
        if key not in memo:
            d, t, _ = dev[uid]
            v = stats(t, d["baseline"] + [d["options"][j]["points"]], d["g"])
            memo[key] = (
                v["matched"] - before[uid]["matched"],
                v["coveredM"] - before[uid]["coveredM"],
                v["full"] - before[uid]["full"],
            )
        return memo[key]

    trials = []
    for blend in candidate_blends():
        ranked_scores = {uid: ranked(d, blend) for uid, (d, _, _) in dev.items()}
        scopes = {}
        value = 0.0
        for group in ("inner", "calibrate"):
            scores = {u: s for u, s in ranked_scores.items() if dev[u][2] == group}
            measures = []
            for frac, importance in ((0.05, 1), (0.10, 0.4), (0.15, 0.15)):
                eligible = top_budget(scores, frac)
                count = len(eligible)
                hit, length, full = np.sum(
                    [delta(u, idx[0]) for u, idx in eligible.items()], axis=0
                )
                value += importance * (hit + 0.032 * length + 0.25 * full) / max(1, count)
                measures.append(
                    dict(
                        workload=count,
                        matched=int(hit),
                        coveredM=round(float(length), 3),
                        full=int(full),
                    )
                )
            scopes[group] = measures
        trials.append(dict(weights=blend, value=value, panels=scopes))
    previous = trials[0]
    good = [
        r
        for r in trials
        if all(
            r["panels"][s][0]["matched"] >= previous["panels"][s][0]["matched"]
            for s in ("inner", "calibrate")
        )
    ]
    best = max(good, key=lambda r: r["value"])
    blend = best["weights"]
    base_card = read(prior.WEIGHTS.with_suffix(".json"))
    # The live threshold targets the incumbent's calibration workload. Equal-
    # workload ranking is also tested independently of this score cutoff.
    pool = {uid: d for uid, (d, _, group) in dev.items() if group == "calibrate"}
    old_count = sum(
        len(chosen(d, ranked(d, (1, 0, 0, 0)), base_card["reviewThreshold"])) for d in pool.values()
    )
    scores = {uid: ranked(d, blend) for uid, d in pool.items()}
    selected = sorted(
        [float(sc[j]) for uid, sc in scores.items() for j in chosen(pool[uid], sc, 0)], reverse=True
    )
    target = old_count
    threshold = (
        float((selected[target - 1] + selected[target]) / 2)
        if 0 < target < len(selected)
        else (0.0 if target else 1.01)
    )
    card = dict(
        version=ranker.VERSION,
        engine=digest(Path(ranker.__file__)),
        weights=digest(ranker.WEIGHTS),
        priorWeights=digest(prior.WEIGHTS),
        priorEngine=digest(Path(prior.__file__)),
        blend=blend,
        reviewThreshold=threshold,
        priorThreshold=base_card["reviewThreshold"],
    )
    write(ranker.CARD, card)
    write(
        OUT / "calibration.json",
        dict(
            chosen=best,
            before=previous,
            calibrationTarget=target,
            threshold=threshold,
            alternatives=trials,
        ),
    )


def freeze(split):
    _, card = ranker.registered()
    d = components(split)
    old = {u: ranked(r, (1, 0, 0, 0)) for u, r in d.items()}
    new = {u: ranked(r, card["blend"]) for u, r in d.items()}
    first = top_budget(old, 0.05)
    last = top_budget(new, 0.05)
    out = {
        u: dict(
            automatic=[],
            beforeFixed=first.get(u, []),
            afterFixed=last.get(u, []),
            beforeLive=chosen(r, old[u], card["priorThreshold"]),
            afterLive=chosen(r, new[u], card["reviewThreshold"]),
        )
        for u, r in d.items()
    }
    for picks in out.values():
        picks["agreementLive"] = [i for i in picks["afterLive"] if i in picks["beforeLive"]]
    file = EXTRA / (split + "-frozen.json")
    write(file, out)
    write(
        OUT / (split + "-seal.json"),
        dict(
            model=digest(ranker.CARD),
            components=digest(OUT / (split + "-components-seal.json")),
            choices=digest(file),
        ),
    )


def grade(split):
    file = EXTRA / (split + "-frozen.json")
    seal = read(OUT / (split + "-seal.json"))
    release = read(OUT / "model-freeze.json")
    assert (
        seal["model"] == digest(ranker.CARD)
        and release["model"] == digest(ranker.CARD)
        and release["enrolment"] == digest(OUT / "enrolment.json")
        and seal["choices"] == digest(file)
        and seal["components"] == digest(OUT / (split + "-components-seal.json"))
    )
    for other in FRESH:
        assert release["blindChoices"][other] == digest(OUT / (other + "-seal.json"))
    chosen_lines = read(file)
    rows = compare(split, components(split), chosen_lines)
    write(OUT / (split + "-scores.json"), rows)
    total = {
        k: {
            **summary([r[k] for r in rows]),
            "checks": sum(len(r[k]) for r in chosen_lines.values()),
        }
        for k in next(iter(chosen_lines.values()))
    }
    write(OUT / (split + "-summary.json"), dict(roofs=len(rows), **total))


def lock_confirmation():
    roster = {}
    ids = {}
    tiles = {}
    photos = {}
    for split in (*FIT, "calibrate", *REPLAY, *FRESH):
        rows = inputs(split)
        ids[split] = {r["id"] for r in rows}
        tiles[split] = {r["tile"] for r in rows}
        photos[split] = {r["photo"] for r in rows}
        assert len(ids[split]) == len(rows)
        roster[split] = dict(
            roofs=len(rows), tiles=sorted(tiles[split]), inputs=digest(WORK / split / "inputs.json")
        )
    for a, b in combinations(roster, 2):
        for groups in (ids, tiles, photos):
            assert groups[a].isdisjoint(groups[b]), (a, b)
    card = read(ranker.CARD)
    assert card["weights"] == digest(ranker.WEIGHTS)
    # Do this before the first use of a confirmation answer, after the two
    # prediction files exist, so neither town can influence the other.
    write(
        OUT / "model-freeze.json",
        dict(
            model=digest(ranker.CARD),
            weights=card["weights"],
            source=digest(REPORT / "sources.json"),
            enrolment=digest(OUT / "enrolment.json"),
            training=digest(OUT / "training.json"),
            calibration=digest(OUT / "calibration.json"),
            rosters=roster,
            blindChoices={s: digest(OUT / (s + "-seal.json")) for s in FRESH},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("features", "train", "components", "calibrate", "freeze", "lock", "grade"),
    )
    p.add_argument("split", nargs="?")
    args = p.parse_args()
    if args.action == "features":
        prepare(args.split)
    elif args.action == "train":
        train()
    elif args.action == "components":
        score_components(args.split)
    elif args.action == "calibrate":
        calibrate()
    elif args.action == "freeze":
        freeze(args.split)
    elif args.action == "lock":
        lock_confirmation()
    else:
        grade(args.split)
