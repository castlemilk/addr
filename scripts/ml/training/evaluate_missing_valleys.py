"""Freeze additive model drawings, then score original human edits, diagnosed misses and fresh roofs."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from shapely.geometry import LineString

from .. import missing_valley_policy as policy
from .. import missing_valley_release as release
from .. import missing_valleys as model
from ..scene_training import atomic_json
from . import missing_valley_inputs as data
from . import missing_valley_roster as roster
from .prepare_parallel_folds import compressed, saved

V = data.V
WIDE = "v37 wider"
OUT = roster.OUT
SEAL, DRAW = OUT / "drawing-seal.json", OUT / "drawings.json.gz"
AREAS = ("confirmation", "human", "fresh")


def tasks():
    return [j for a in AREAS for j in data.jobs(a)]


def options_paths(area, t):
    root = roster.WORK / "evaluation-inputs"
    return root / (area + "-" + t + ".json.gz"), root / (area + "-" + t + ".npz")


def prepared_model():
    return [
        model.edge.digest(p)
        for p in (model.__file__, model.field.__file__, model.NETWORK, model.previous.CARD)
    ]


def prepare(job):
    p, n = options_paths(*job)
    bases = data.base(*job)
    windows = []
    xx = []
    for uid, im, roof, g in data.frames(*job):
        base = bases[uid]
        if roster.old.run.batch.fingerprint(im, roof, g) != base["input"]:
            raise ValueError("Source image or footprint changed")
        opts, x = model.features(im, roof, g, base["base"], base["candidates"])
        windows.append(dict(id=uid, input=base["input"], options=opts))
        if len(opts):
            xx.append(x)
    compressed(p, dict(checkpoint=prepared_model(), roofs=windows))
    np.savez_compressed(n, x=np.concatenate(xx) if xx else np.empty((0, 0), np.float32))
    print("Prepared drawing inputs", job, len(windows), flush=True)


def identity():
    release.registered()
    return dict(
        checkpoint=model.edge.digest(release.CARD),
        verifierCalibration=model.edge.digest(OUT / "final-calibration.json"),
        parent=model.edge.digest(model.previous.CARD),
        ancestorBenchmark=model.edge.digest(roster.previous.SEAL),
        train=[
            model.edge.digest(OUT / n)
            for n in (
                "detector-fit.json",
                "ranker-fit.json",
                "evidence-fit.json",
                "return-fit.json",
                "calibration.json",
            )
        ],
        fresh=[model.edge.digest(p) for p in (roster.MANIFEST, roster.SHAPES)],
        diagnostic=model.edge.digest(OUT / "diagnosis-source.json"),
        metric=model.edge.digest(roster.old.metric.__file__),
        scoring=model.edge.digest(roster.old.__file__),
        evaluation=model.edge.digest(__file__),
    )


def check_additions(before, after, changes, take, roof, g):
    prefix = [(q["id"], q["kind"], q["points"]) for q in before["lines"]]
    actual = [(q["id"], q["kind"], q["points"]) for q in after["lines"]]
    if (
        actual[: len(prefix)] != prefix
        or len(actual) != len(prefix) + len(take)
        or before["apexes"] != after["apexes"]
        or len(set(q[0] for q in actual)) != len(actual)
    ):
        raise ValueError("A branch replaced or duplicated a baseline stroke")
    added = np.array([q["points"] for q in changes]).reshape(-1, 2, 2)
    if (
        any(not roof.buffer(0.026 / g).covers(LineString(q)) for q in added)
        or model.pairwise(
            added, np.array([q["points"] for q in before["lines"]]).reshape(-1, 2, 2), g
        ).any()
    ):
        raise ValueError("A proposed new branch overlaps a prior stroke or leaves the roof")


def assemble(job):
    from .fit_missing_valley_policy import predictions

    cfg, _ = release.registered()
    if saved(options_paths(*job)[0])["checkpoint"] != prepared_model():
        raise ValueError("Model used to form proposals has changed")
    opts_by = predictions(job, evaluate=True)
    bases = data.base(*job)
    rows = []
    area, t = job
    for uid, im, roof, g in data.frames(area, t):
        b = bases[uid]
        batch, detector, proof, eaves = opts_by[uid]
        if batch["input"] != b["input"] or b["input"] != roster.old.run.batch.fingerprint(
            im, roof, g
        ):
            raise ValueError("Unregistered input in drawing")
        options = batch["options"]
        before = b["base"]
        votes = policy.corroboration(options, g)
        outputs = {}
        for name, setting in ((V[1], "automatic"), (WIDE, "wider")):
            scores = policy.score(options, detector, proof, eaves, votes, cfg["rules"][setting])
            take = model.select(options, scores, g, cfg["threshold"], cfg["limit"])
            graph = release.apply(before, roof, g, options, scores, take)
            check_additions(before, graph, graph["missingValleyChanges"], take, roof, g)
            outputs[name] = (graph, scores)
        after, s = outputs[V[1]]
        wide = outputs[WIDE][0]
        rows.append(
            dict(
                panel=area,
                tile=t,
                id=uid,
                g=g,
                input=b["input"],
                changes=after["missingValleyChanges"],
                wideChanges=wide["missingValleyChanges"],
                candidates=[
                    {**q, "score": round(float(ss), 7)} for q, ss in zip(options, s, strict=True)
                ],
                **{
                    V[0]: roster.old.compact(before),
                    V[1]: roster.old.compact(after),
                    WIDE: roster.old.compact(wide),
                },
            )
        )
    return rows


@cache
def drawings():
    if roster.old.earlier.read(SEAL) != {**identity(), "drawings": model.edge.digest(DRAW)}:
        raise ValueError("Sealed benchmark differs")
    return {(r["panel"], r["id"]): r for r in saved(DRAW)}


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    train = set()
    for name, key in (
        ("detector-fit", "trainingIds"),
        ("ranker-fit", "trainingIds"),
        ("calibration", "roofIds"),
    ):
        ids = roster.old.earlier.read(OUT / (name + ".json"))[key]
        if train & set(ids) or len(set(ids)) != len(ids):
            raise ValueError("Development roofs overlap")
        train.update(ids)
    earlier = roster.previous.drawings()
    expected = {(a, u) for a, u in earlier if a in ("confirmation", "human")}
    fresh = [q["id"] for block in saved(roster.SHAPES).values() for q in block]
    if (
        set(fresh) & ({u for _, u in earlier} | train)
        or {u for _, u in expected} & train
        or len(fresh) != len(set(fresh))
    ):
        raise ValueError("Test roster overlaps a training or previous test roof")
    with ProcessPoolExecutor(workers, initializer=roster.old.run.train.dev.init) as pool:
        rows = [r for b in pool.map(assemble, tasks()) for r in b]
    ids = {(r["panel"], r["id"]) for r in rows}
    if ids != expected | {("fresh", u) for u in fresh} or len(ids) != len(rows):
        raise ValueError("Missing evaluation roofs")
    for r in rows:
        if r["panel"] != "fresh" and earlier[r["panel"], r["id"]][V[0]] != r[V[0]]:
            raise ValueError("The v36.1 baseline changed")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": model.edge.digest(DRAW)})
    print("Sealed", Counter(r["panel"] for r in rows), flush=True)


def grade(job):
    area, t = job
    return roster.old.grade(
        (area, t, None), frozen=drawings(), versions=(V[0], WIDE, V[1]), source_files=roster.files
    )


def target_rows(scored):
    cfg, _ = release.registered()
    grouped = {}
    for r in saved(OUT / "diagnosed-branches.json.gz"):
        grouped.setdefault(r["roof"], []).append(r)
    before = roster.previous.drawings()
    result = []
    for (a, u), r in drawings().items():
        if a != "confirmation" or u not in grouped:
            continue
        items = sorted(grouped[u], key=lambda q: q["index"])
        truth = [q["points"] for q in items]
        old = before[a, u]
        candidates = r["candidates"]
        options = [q for q in candidates if q["source"] != "earlier"]
        available = dict(roster.old.run.old.compare("valley", truth, candidates, r["g"]))
        novel = dict(roster.old.run.old.compare("valley", truth, options, r["g"]))
        confident = [q for q in candidates if q["score"] >= cfg["threshold"]]
        high = dict(roster.old.run.old.compare("valley", truth, confident, r["g"]))
        added = dict(roster.old.run.old.compare("valley", truth, r["changes"], r["g"]))
        source = scored[a, u][V[1]]
        wide = scored[a, u][WIDE]
        baseline = np.array([q["points"] for q in old[V[0]]["lines"]]).reshape(-1, 2, 2)
        for j, q in enumerate(items):
            old_gate = ""
            if q["group"] == "skipped":
                former = np.array([old["candidates"][q["oldCandidate"]]["points"]])
                if model.pairwise(former, baseline, r["g"]).any():
                    old_gate = "overlaps an existing fold"
                elif model.edge.affinity(former, baseline, r["g"])[0][0, 3]:
                    old_gate = "crosses an existing fold"
                else:
                    old_gate = "available for rescoring"
            result.append(
                dict(
                    group=q["group"],
                    roof=u,
                    tile=r["tile"],
                    reference=q["index"],
                    metres=q["length"],
                    new_search=j in novel,
                    has_candidate=j in available,
                    above_threshold=j in high,
                    matched=q["index"] in source["matches"],
                    full=q["index"] in source["whole"],
                    wide_matched=q["index"] in wide["matches"],
                    wide_full=q["index"] in wide["whole"],
                    added_stroke=(r["changes"][added[j]]["id"] if j in added else ""),
                    selected_source=(r["changes"][added[j]]["evidence"] if j in added else ""),
                    old_candidate_check=old_gate,
                )
            )
    return result


def score(workers):
    with ProcessPoolExecutor(workers, initializer=roster.old.run.train.dev.init) as pool:
        rows = [r for b in pool.map(grade, tasks()) for r in b]
    lookup = {(r["panel"], r["id"]): r for r in rows}
    if set(lookup) != set(drawings()) or len(lookup) != len(rows):
        raise ValueError("Incomplete scoring")
    panels = {}
    for name in AREAS:
        sub = [r for r in rows if r["panel"] == name]
        panel = {v: roster.old.summary(sub, v) for v in (*V, WIDE)}
        panel.update(
            added=sum(len(r["changes"]) for r in sub),
            widerAdded=sum(len(drawings()[r["panel"], r["id"]]["wideChanges"]) for r in sub),
            widerGains=sum(len(set(r[WIDE]["matches"]) - set(r[V[0]]["matches"])) for r in sub),
            widerLosses=sum(len(set(r[V[0]]["matches"]) - set(r[WIDE]["matches"])) for r in sub),
            changed=sum(bool(r["changes"]) for r in sub),
            gains=sum(len(set(r[V[1]]["matches"]) - set(r[V[0]]["matches"])) for r in sub),
            losses=sum(len(set(r[V[0]]["matches"]) - set(r[V[1]]["matches"])) for r in sub),
            missedWithCandidate=sum(r["missedWithCandidate"] for r in sub),
        )
        panels[name] = panel
    older = roster.old.earlier.read(roster.previous.OUT / "comparison.json")["panels"]
    for k, o in (("human", "Mooroolbark"), ("confirmation", "confirmation")):
        if panels[k][V[0]] != older[o][V[0]]:
            raise ValueError("Archived v36.1 metrics did not reproduce")
    outcomes = target_rows(lookup)
    counts = {}
    for group, n in (("absent", 86), ("skipped", 43)):
        items = [q for q in outcomes if q["group"] == group]
        if len(items) != n:
            raise ValueError("Frozen miss identities changed")
        counts[group] = {
            k: sum(q[k] for q in items)
            for k in (
                "new_search",
                "has_candidate",
                "above_threshold",
                "matched",
                "full",
                "wide_matched",
                "wide_full",
            )
        }
        counts[group]["total"] = n
        counts[group]["oldChecks"] = dict(
            Counter(q["old_candidate_check"] for q in items if q["old_candidate_check"])
        )
    keys = ("fullValleys", "coveredM", "missed", "false")
    pairs = []
    for t in roster.TILES:
        sub = [r for r in rows if r["panel"] == "fresh" and r["tile"] == t]
        a, b = (roster.old.summary(sub, v) for v in V)
        pairs.append([b[k] - a[k] for k in keys])
    rng = np.random.default_rng(3713)
    boot = np.array(pairs)[rng.integers(len(pairs), size=(3000, len(pairs)))].sum(1)
    ci = dict(zip(keys, np.percentile(boot, [2.5, 97.5], axis=0).T.round(2).tolist(), strict=True))
    atomic_json(
        OUT / "comparison.json",
        dict(panels=panels, diagnosed=counts, fresh95=ci, seal=model.edge.digest(SEAL)),
    )
    compressed(OUT / "scores.json.gz", rows)
    with (OUT / "diagnosed-outcomes.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(outcomes[0]))
        w.writeheader()
        w.writerows(outcomes)
    with (OUT / "per-roof.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "area",
                "tile",
                "roof",
                "version",
                "marked",
                "full",
                "length_m",
                "marked_m",
                "misses",
                "false",
                "unconfirmed",
                "added",
            )
        )
        for r in rows:
            for v in (*V, WIDE):
                q = r[v]
                w.writerow(
                    (
                        r["panel"],
                        r["tile"],
                        r["id"],
                        v,
                        q["marked"],
                        len(q["whole"]),
                        q["coveredM"],
                        q["markedM"],
                        q["missed"],
                        q["false"],
                        q["unconfirmed"],
                        {
                            V[0]: 0,
                            V[1]: len(r["changes"]),
                            WIDE: len(drawings()[r["panel"], r["id"]]["wideChanges"]),
                        }[v],
                    )
                )
    print(panels, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "seal", "score"))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if a.stage == "prepare":
        with ProcessPoolExecutor(a.workers, initializer=roster.old.run.train.dev.init) as pool:
            list(pool.map(prepare, tasks()))
    elif a.stage == "seal":
        seal(a.workers)
    else:
        score(a.workers)
