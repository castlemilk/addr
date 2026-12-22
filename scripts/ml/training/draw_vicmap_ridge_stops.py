"""Select an endpoint policy on development roofs and freeze its final drawing before evaluation."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import vicmap_ridge_stops as model
from .. import vicmap_stop_distance as distance
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import check_vicmap_junction_edits as previous
from . import draw_vicmap_junction_ends as grading
from . import fit_vicmap_ridge_stops as fit
from . import fit_vicmap_stop_distance as distance_fit
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import vicmap_junction_sources as sources
from .fit_mooroolbark_vicmap import seed
from .fit_vicmap_ridge_stops import OUT, PARENT

OPTIONS = {
    scope + "-" + label: dict(scope=scope, penalty=penalty, gain=gain)
    for scope in ("junction", "ridges", "creases")
    for label, penalty, gain in [
        ("optical", 0.012, 0.025),
        ("balanced", 0.028, 0.055),
        ("strict", 0.050, 0.095),
    ]
}
OPTIONS["control"] = dict(scope="junction", penalty=1.0, gain=1.0)
OPTIONS.update(
    {
        f"distance-{scope}-{label}": dict(
            scope=scope, mode="distance", margin=margin, scale=scale, trimOnly=trim
        )
        for scope in ("junction", "ridges", "creases")
        for label, margin, scale, trim in [
            ("open", 0.18, 1.0, False),
            ("moderate", 0.32, 0.85, False),
            ("strong", 0.55, 1.0, False),
            ("overrun", 0.28, 1.0, True),
        ]
    }
)
# An independent add-only check of skipped optical traces. A development run may choose zero additions.
RECOVERY = {"off": None, "strict": (0.69, 0.40), "supported": (0.58, 0.31), "joined": (0.51, 0.29)}
CACHED_WEIGHTS = lru_cache(maxsize=1)(fit.weights)


def roster():
    groups = sources.groups()
    dev, extra = previous.extra()
    old_check = groups["check"] + extra
    excluded = {
        r["spatialGroup"]
        for k, r in groups["fit"] + groups["tune"] + dev + old_check
        if k.startswith("ch-")
    }
    available = [
        r
        for r in corpus.records(corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] not in excluded
        and sources.viable(r)
    ]
    new = []
    for cell in sorted({r["spatialGroup"] for r in available}):
        ordered = sorted(
            (r for r in available if r["spatialGroup"] == cell),
            key=lambda r: seed("tip-confirmation/" + r["id"]),
        )
        new.extend(("ch-stop-fresh", sources.survey_row(r)) for r in ordered[:16])
    sets = [groups["fit"], groups["tune"] + dev, old_check, new]
    for i, left in enumerate(sets):
        for right in sets[i + 1 :]:
            if {r["id"] for _, r in left} & {r["id"] for _, r in right} or {
                r["spatialGroup"] for k, r in left if k.startswith("ch-")
            } & {r["spatialGroup"] for k, r in right if k.startswith("ch-")}:
                raise ValueError("Overlapping fitting, calibration or confirmation roofs")
    return sets


def enroll():
    rows = roster()
    meta = {
        key: [
            dict(
                id=r["id"], role=k, chip=first.chip(k, r), cell=r.get("spatialGroup", r.get("cell"))
            )
            for k, r in s
        ]
        for key, s in zip(("fit", "calibrate", "check", "new"), rows, strict=True)
    }
    path = OUT / "enrollment.json"
    if path.exists() and json.loads(path.read_bytes()) != meta:
        raise ValueError("Changed test roster")
    corpus.save(path, meta)
    jobs = rows[-1]
    first.make_maps(jobs)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(sources.sources, jobs))
    print("Enrolled", list(map(len, rows)), flush=True)


def baseline(k, r):
    d, actions = previous.options_for(k, r, "vicmap")
    card = previous.checked_card()
    lines, _ = previous.draw(d["vicmap"], actions, d["g"], card["options"][card["selected"]])
    return d, lines


def endpoints(marks, lines, g):
    """Symmetric along-line endpoint discrepancy for typed one-to-one matches."""
    total, count = 0.0, 0
    for kind in model.KINDS:
        ref = [np.array(m["points"]) * g for m in marks if m["kind"] == kind]
        pred = [np.array(q["points"]) * g for q in lines if q["kind"] == kind]
        for i, j in line_match_pairs([p.tolist() for p in ref], [p.tolist() for p in pred]):
            p, q = ref[i], pred[j]
            u = p[1] - p[0]
            u /= np.linalg.norm(u)
            err = np.abs(np.sort((q - p[0]) @ u) - np.sort((p - p[0]) @ u))
            total += float(err.clip(0, 4).sum())
            count += 2
    return total, count


def probe(k, r, frame):
    rng = np.random.default_rng(seed("stop-dev-probe/" + r["id"]))
    obs = []
    for p, u, kind, length, tag in fit.axes(k, r, rng, frame.g):
        if tag != "marked" or model.sample(frame.eave, p.reshape(1, 1, 2)).item() < 0.8:
            continue
        shift = float(rng.choice([0.0, 0.0, -1.6, -0.8, 0.8, 1.6, 2.0]))
        if length + shift < 2.0:
            continue
        angle = rng.normal(0.0, 0.043)
        v = u[::-1] * [-1, 1]
        axis = u * np.cos(angle) + v * np.sin(angle)
        centre = p + v * rng.normal(0.0, 0.10) / frame.g
        path = np.array([centre - length * axis / frame.g, centre + shift * axis / frame.g])
        obs.append((path, kind, shift))
    rng.shuffle(obs)
    obs = obs[:18]
    stats = defaultdict(Counter)
    if obs:
        paths = np.array([q[0] for q in obs])
        scores, dists = model.scan(frame, paths, [q[1] for q in obs], CACHED_WEIGHTS())
        corrections = distance.estimates(
            frame, paths, [q[1] for q in obs], CACHED_WEIGHTS(), distance_fit.weights()
        )
        for (p, _, offset), score, dist, predicted in zip(
            obs, scores, dists, corrections, strict=True
        ):
            for name, opt in OPTIONS.items():
                if opt.get("mode") == "distance":
                    shift = (
                        predicted * opt["scale"]
                        if abs(predicted) >= opt["margin"]
                        and (not opt["trimOnly"] or predicted < 0)
                        else 0.0
                    )
                else:
                    move, gain, _ = model.best_stop(
                        score, np.linalg.norm(p[1] - p[0]) * frame.g, dist, opt["penalty"]
                    )
                    shift = move if gain > opt["gain"] else 0.0
                estimate = offset + shift
                stats[name].update(
                    dict(
                        tips=1,
                        before=abs(offset),
                        after=abs(estimate),
                        within50=int(abs(estimate) <= 0.5),
                        beforeWithin50=int(abs(offset) <= 0.5),
                    )
                )
    return stats


def admission(frame, base, proposals):
    """Check previously skipped spans against actual roof contacts and both native endpoint neighborhoods."""
    if not proposals:
        return []
    paths = np.array([q["points"] for q in proposals])
    kinds = [model.KINDS.index(q["kind"]) for q in proposals]
    u = model.units(paths)
    weight = CACHED_WEIGHTS()
    aa = model.endpoint_score(weight, frame.features(paths[:, 0], -u, kinds))
    bb = model.endpoint_score(weight, frame.features(paths[:, 1], u, kinds))
    results = []
    for q, p, s1, s2 in zip(proposals, paths, aa, bb, strict=True):
        if q["kind"] not in ("ridge", "hip", "valley") or q["level"] not in ("strict", "span"):
            continue
        g = frame.g
        coords = p * g
        line = LineString(coords)
        if line.length < 2.0 or model.sample(frame.eave, np.linspace(*p, 25)[None]).min() < -0.25:
            continue
        occupied = [LineString(np.array(o["points"]) * g) for o in base]
        if any(
            line.intersection(a.buffer(0.55, cap_style="flat")).length
            > 0.46 * min(line.length, a.length)
            for a in occupied
        ):
            continue
        if any(
            line.crosses(a)
            and line.boundary.distance(line.intersection(a)) > 0.38
            and a.boundary.distance(line.intersection(a)) > 0.38
            for a in occupied
        ):
            continue
        pins = model.sample(frame.eave, p[None])[0] < 0.65
        pins |= np.array(
            [any(pt.distance(a.boundary) < 0.60 for a in occupied) for pt in line.boundary.geoms]
        )
        if not pins.any():
            continue
        results.append((q, float((s1 + s2) * 0.5), int(pins.sum())))
    return sorted(results, key=lambda a: a[0]["score"] + 0.45 * a[1] + 0.04 * a[2], reverse=True)


def augment(base, pool, policy, g):
    if RECOVERY[policy] is None:
        return base, []
    conf, tip = RECOVERY[policy]
    added = []
    for q, s, num in pool:
        if q["score"] < conf or s < tip or (policy == "joined" and num != 2):
            continue
        p = LineString(np.asarray(q["points"]) * g)
        if any(p.distance(LineString(np.asarray(o["points"]) * g)) < 0.42 for o in added):
            continue
        added.append(dict(q, source="endpoint-supported optical recovery"))
        if len(added) == 2:
            break
    return base + added, added


def displacements(frame, base, choices):
    if not choices:
        return []
    paths = np.array([np.array(base[n]["points"])[[1 - j, j]] for n, j, _, _ in choices])
    kinds = [model.KINDS.index(base[n]["kind"]) for n, _, _, _ in choices]
    return distance.estimates(frame, paths, kinds, CACHED_WEIGHTS(), distance_fit.weights())


def render(frame, base, choices, shifts, opt):
    if opt.get("mode") == "distance":
        return distance.apply(frame, base, choices, shifts, opt)
    return model.draw(frame, base, choices, opt)


def dev(job):
    k, r = job
    cv2.setNumThreads(1)
    d, base = baseline(k, r)
    im, roof, g = field.photo_roof(k, r)
    frame = model.StopPhoto(im, roof, g)
    choices = model.prepare(frame, base, CACHED_WEIGHTS())
    shifts = displacements(frame, base, choices)
    marks = field.labels(k, r)
    cache = {}

    def grade(ls):
        key = json.dumps(ls, sort_keys=True)
        if key not in cache:
            m, hits = grading.grade(marks, ls, g, k.startswith("ch-"))
            err, n = endpoints(marks, ls, g)
            cache[key] = dict(m, tipError=err, tips=n)
        return cache[key]

    stats = {}
    for name, opt in OPTIONS.items():
        ls, edits = render(frame, base, choices, shifts, opt)
        stats[name] = dict(grade(ls), shifts=len(edits))
    pool = admission(frame, base, d["proposals"])
    rec = {}
    for pol in RECOVERY:
        ls, added = augment(base, pool, pol, g)
        rec[pol] = dict(grade(ls), additions=len(added))
    return k, stats, probe(k, r, frame), rec


def calibration():
    jobs = roster()[1]
    agg, probes, rec = (
        defaultdict(lambda: defaultdict(Counter)),
        defaultdict(Counter),
        defaultdict(lambda: defaultdict(Counter)),
    )
    with ProcessPoolExecutor(6) as pool:
        for k, stats, pr, rec_stats in pool.map(dev, jobs, chunksize=2):
            domain = "survey" if k.startswith("ch-") else "local"
            for name, s in stats.items():
                agg[domain][name].update(s)
            for name, p in pr.items():
                probes[name].update(p)
            for name, s in rec_stats.items():
                rec[domain][name].update(s)

    def value(b, s):
        return (
            1.2 * (b["missed"] - s["missed"])
            - 1.1 * (s["confirmedFalse"] - b["confirmedFalse"])
            - 1.5 * (s["markedNonfoldHits"] - b["markedNonfoldHits"])
            + (s["coveredM"] - b["coveredM"]) / 4
            + 0.45 * (b["tipError"] - s["tipError"] + 0.65 * (s["tips"] - b["tips"]))
        ) / max(1, b["marked"])

    utility = {
        n: sum(
            w * value(agg[k]["control"], agg[k][n]) for k, w in [("local", 0.45), ("survey", 0.55)]
        )
        + 0.12 * (probes[n]["before"] - probes[n]["after"]) / max(1, probes[n]["tips"])
        for n in OPTIONS
    }
    chosen = max(
        OPTIONS,
        key=lambda n: (round(utility[n], 8), OPTIONS[n].get("gain", OPTIONS[n].get("margin", 0))),
    )
    recvalue = {
        n: sum(w * value(rec[k]["off"], rec[k][n]) for k, w in [("local", 0.45), ("survey", 0.55)])
        for n in RECOVERY
    }
    recover = max(RECOVERY, key=lambda n: (round(recvalue[n], 8), n == "off"))
    corpus.save(
        OUT / "calibration.json",
        dict(
            policy=chosen,
            recovery=recover,
            utility=utility,
            recoveryUtility=recvalue,
            metrics=agg,
            probes=probes,
            recoveryMetrics=rec,
            weights=old.sha(OUT / "stop-weights.npz"),
            distance=old.sha(OUT / "distance-weights.npz"),
            source=old.sha(Path(__file__)),
            options=OPTIONS,
        ),
    )
    print("Development selected", chosen, recover, "probe", dict(probes[chosen]), flush=True)


def card():
    c = json.loads((OUT / "calibration.json").read_bytes())
    if (
        c["source"] != old.sha(Path(__file__))
        or c["weights"] != old.sha(OUT / "stop-weights.npz")
        or c["distance"] != old.sha(OUT / "distance-weights.npz")
    ):
        raise ValueError("Changed calibration or model")
    return c


def output(im, roof, g, base, proposals):
    c = card()
    f = model.StopPhoto(im, roof, g)
    ch = model.prepare(f, base, CACHED_WEIGHTS())
    ls, ed = render(f, base, ch, displacements(f, base, ch), OPTIONS[c["policy"]])
    return (
        *augment(
            ls, admission(f, ls, proposals) if c["recovery"] != "off" else [], c["recovery"], g
        ),
        ed,
    )


def blind(job):
    k, r, archived = job
    cv2.setNumThreads(1)
    if any(key in r for key in ("internalLines", "faces", "apexes")):
        raise ValueError("Survey labels reached inference")
    d = sources.load(r["id"])
    if first.chip(k, r) != d["chip"] or d["role"] != k:
        raise ValueError("Wrong native image or roof")
    base = archived if archived is not None else baseline(k, r)[1]
    im, roof, g = field.photo_roof(k, r)
    ls, added, ed = output(im, roof, g, base, d["proposals"])
    new = dict(
        id=r["id"], role=k, g=g, chip=d["chip"], arm="ridge-stops", lines=ls, added=added, edits=ed
    )
    out = [new]
    if archived is None:
        for arm, lines in [
            ("vicmap-checked", base),
            ("vicmap", d["vicmap"]),
            ("swiss", d["swiss"]),
        ]:
            out.append(dict(new, arm=arm, lines=lines, added=[], edits=[]))
    return out


def bound():
    return {
        k: old.sha(p)
        for k, p in dict(
            drawings=OUT / "drawings.jsonl",
            weights=OUT / "stop-weights.npz",
            training=OUT / "training.json",
            roster=OUT / "enrollment.json",
            calibration=OUT / "calibration.json",
            distance=OUT / "distance-weights.npz",
            distanceCard=OUT / "distance-training.json",
            distanceEngine=Path(distance.__file__),
            engine=Path(model.__file__),
            recipe=Path(__file__),
            control=sources.bound(PARENT, "checked-drawings.jsonl"),
        ).items()
    }


def freeze():
    prev = {
        r["id"]: r
        for r in corpus.records(sources.bound(PARENT, "checked-drawings.jsonl"))
        if r["arm"] == "vicmap-checked"
    }
    fitset, dev, oldset, new = roster()
    if set(prev) != {r["id"] for k, r in oldset} or set(
        json.loads((OUT / "training.json").read_bytes())["fitRoofs"]
    ) - {r["id"] for k, r in fitset}:
        raise ValueError("Unknown split or historical control")
    jobs = [(k, sources.survey_row(r), prev[r["id"]]["lines"]) for k, r in oldset] + [
        (k, r, None) for k, r in new
    ]
    with ProcessPoolExecutor(6) as pool:
        rows = [o for group in pool.map(blind, jobs, chunksize=2) for o in group]
    corpus.jsonl(OUT / "drawings.jsonl", rows)
    corpus.save(OUT / "seal.json", bound())
    print("Frozen", len(jobs), "roofs", flush=True)


def predict(uid):
    base = previous.predict(uid, "vicmap")
    row = next(r for r in corpus.records(old.parent("corpus.jsonl")) if r["id"] == uid)
    d = sources.inference_inputs("predict", row)
    im, roof, g = field.photo_roof("predict", row)
    ls, add, ed = output(im, roof, g, base["lines"], d["proposals"])
    return dict(id=uid, g=g, chip=base["chip"], arm="ridge-stops", lines=ls, added=add, edits=ed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["enroll", "calibrate", "freeze", "predict"])
    p.add_argument("id", nargs="?")
    arg = p.parse_args()
    if arg.mode == "predict":
        print(json.dumps(predict(arg.id), allow_nan=False))
    else:
        {"enroll": enroll, "calibrate": calibration, "freeze": freeze}[arg.mode]()
