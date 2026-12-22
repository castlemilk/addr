"""Learn which existing fold to keep when cleanup would remove a plausible roof crest."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import evaluate_vicmap_fold_rescue as judge
from . import fit_vicmap_fold_rescue as fit
from . import guard_vicmap_fold_endpoints as ends
from . import vicmap_rescue_roofs as roofs
from .vicmap_rescue_roofs import OUT

FINAL = OUT / "crest-check"
model = fit.model


def read(p):
    return json.loads(p.read_bytes())


@lru_cache(maxsize=1)
def new_roofs():
    groups = roofs.roster()
    known = (
        [z for rows in groups.values() for z in rows] + ends.new_roofs() + ends.moves.bank.extras()
    )
    ids = {r["id"] for _, r in known}
    photos = {roofs.source.vectors.chip(k, r) for k, r in known}
    cells = {r["spatialGroup"] for _, r in groups["fresh"]}
    pool = [
        r
        for r in roofs.corpus.records(roofs.corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and r["id"] not in ids
        and r["image"]["sha256"] not in photos
        and roofs.sources.viable(r)
    ]
    rows = []
    for cell in sorted(cells):
        group = roofs.source.order(
            [r for r in pool if r["spatialGroup"] == cell], "crest-survival-confirmation/"
        )
        for r in group[:4]:
            if r["id"] in ids or r["image"]["sha256"] in photos:
                raise ValueError("Repeated roof or aerial in crest confirmation")
            ids.add(r["id"])
            photos.add(r["image"]["sha256"])
            rows.append(("ch-crest-fresh", roofs.sources.survey_row(r)))
    return rows


def enroll():
    rows = new_roofs()
    manifest = [
        dict(id=r["id"], cell=r["spatialGroup"], chip=roofs.source.vectors.chip(k, r))
        for k, r in rows
    ]
    dest = FINAL / "enrollment.json"
    if dest.exists() and read(dest) != manifest:
        raise ValueError("Crest confirmation set changed")
    roofs.corpus.save(dest, manifest)
    roofs.source.vectors.make_maps(rows)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(fit.prepared, rows, chunksize=2))
    print("Reserved independent survey roofs", len(rows), flush=True)


def related(p, k, g):
    """Identify overlapping like-typed traces of a single axis; end-to-end segments stay distinct."""
    p = p * g
    size, u = model.axes(p)
    along = np.einsum("abed,ad->abe", p[None] - p[:, None, :1], u)
    common = np.minimum(size[:, None], along.max(2)) - np.maximum(0, along.min(2))
    offset = abs(
        np.einsum("abd,ad->ab", p.mean(1)[None] - p.mean(1)[:, None], u[:, ::-1] * [-1, 1])
    )
    same = (
        (abs(u @ u.T) >= np.cos(np.deg2rad(8)))
        & (common >= 0.72 * np.maximum(size[:, None], size))
        & (offset <= np.clip(0.08 * np.minimum(size[:, None], size), 0.50, 1.25))
        & (k[:, None] == k[None])
    )
    np.fill_diagonal(same, False)
    return same & same.T


def descriptors(a):
    lines = json.loads(str(a["base"]))
    n = len(lines)
    if not n:
        return np.empty((0, 0)), np.empty((0, 0), bool)
    p = a["paths"][:n]
    g = float(a["g"])
    kinds = np.array([model.KINDS.index(q["kind"]) for q in lines])
    inherited = np.array([q.get("source") == "inherited" for q in lines])
    same = related(p, kinds, g)
    scores = np.array([q.get("score", -1.0) for q in lines])
    cols = [
        a["x"][:n],
        np.eye(len(model.KINDS))[kinds],
        inherited,
        scores,
        np.log1p(model.axes(p * g)[0]),
        same.sum(1),
        (same & (inherited[:, None] != inherited)).sum(1),
        np.where(same, scores, 0).max(1),
        np.array([g] * n),
    ]
    return np.column_stack(cols).astype("float32"), same


def example(job):
    cv2.setNumThreads(1)
    k, r = job
    if k not in ("fit", "earlier", "added-fit", "ch-fit"):
        raise ValueError("Cannot use an evaluation roof to learn crest retention")
    a = fit.pack(k, r)
    b = json.loads(str(a["base"]))
    if not b:
        return None
    x, _ = descriptors(a)
    g = float(a["g"])
    paths = a["paths"][: len(b)] * g
    kinds = np.array([q["kind"] for q in b])
    y = np.zeros(len(b), int)
    known = np.full(len(b), k == "ch-fit")
    for mark in fit.field.labels(k, r):
        if mark["kind"] not in (*model.KINDS, "none") or len(mark["points"]) != 2:
            continue
        hit, _ = fit.agreement(paths, model.path(mark) * g)
        known |= hit
        if mark["kind"] != "none":
            y[hit & (kinds == mark["kind"])] = 1
    return (r["id"], k, x[known], y[known]) if known.any() else None


def train():
    jobs = roofs.roster()["fit"] + ends.moves.bank.extras()
    with ProcessPoolExecutor(6) as pool:
        rows = [v for v in pool.map(example, jobs, chunksize=2) if v is not None]
    x = np.vstack([r[2] for r in rows])
    y = np.concatenate([r[3] for r in rows])
    w = np.concatenate(
        [
            np.full(len(z), (1 if k == "ch-fit" else 1.6) / max(1, len(z) / 25))
            for _, k, _, z in rows
        ]
    )
    clf = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=3,
        max_leaf_nodes=7,
        min_samples_leaf=18,
        learning_rate=0.065,
        l2_regularization=2.2,
        early_stopping=False,
        random_state=86327,
    )
    clf.fit(x, y, sample_weight=w)
    weights = fit.trees.export(clf)
    if not np.allclose(
        1 / (1 + np.exp(-fit.trees.endpoint_score(weights, x[:30]))),
        clf.predict_proba(x[:30])[:, 1],
    ):
        raise ValueError("Crest weights differ from fitted classifier")
    path = FINAL / "weights.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **weights)
    roofs.corpus.save(
        FINAL / "training.json",
        dict(
            examples=len(y),
            positive=int(y.sum()),
            roofs=[r[0] for r in rows],
            nativeRoofs=sum(k != "ch-fit" for _, k, _, _ in rows),
            features=x.shape[1],
            weights=fit.old.sha(path),
            source=fit.old.sha(Path(__file__)),
            parent=fit.old.sha(ends.FINAL / "seal.json"),
        ),
    )
    print(
        "Learned retention from",
        len(y),
        "drawn creases on",
        len(rows),
        "separate roofs",
        flush=True,
    )


@lru_cache(maxsize=1)
def weights():
    p = FINAL / "weights.npz"
    d = read(FINAL / "training.json")
    if (
        d["source"] != fit.old.sha(Path(__file__))
        or d["weights"] != fit.old.sha(p)
        or d["parent"] != fit.old.sha(ends.FINAL / "seal.json")
    ):
        raise ValueError("Crest model or input pipeline changed")
    with np.load(p, allow_pickle=False) as w:
        return dict(w)


def evidence(a):
    x, same = descriptors(a)
    prob = (
        1 / (1 + np.exp(-np.clip(fit.trees.endpoint_score(weights(), x), -30, 30)))
        if len(x)
        else np.empty(0)
    )
    return prob, same


OPTIONS = {"unchanged": (1.1, 1.1, False)}
for single in (1.1, 0.82, 0.64, 0.48):
    for pair in (0.55, 0.38, 0.23, 0.10):
        OPTIONS[f"{single:g}/{pair:g}"] = (single, pair, False)
        OPTIONS[f"{single:g}/{pair:g}-length"] = (single, pair, True)


def select(base, edits, g, evidence_rows, thresholds):
    prob, same = evidence_rows
    single, pair, weighted = thresholds
    live = dict(enumerate(base))
    removed = {}
    for e in edits:
        for i, before in zip(e["replaces"], e["before"], strict=True):
            if live.pop(i) != before:
                raise ValueError("Unexpected initial fold in cleanup")
        if e["after"] is None:
            removed[e["slot"]] = e
        else:
            live[e["slot"]] = e["after"]
    protected = []
    for i in sorted(removed, key=lambda j: (-prob[j], j)):
        grouped = any(same[i, j] for j in removed)
        p = model.path(base[i])
        cost = max(1.0, min(24.0, np.linalg.norm(p[1] - p[0]) * g) / 6.0) if weighted else 1.0
        if prob[i] < (min(single, pair / cost) if grouped else single):
            continue
        candidate = base[i]
        if any(
            (j < len(base) and q == base[j] and same[i, j])
            or model.same_axis(p, model.path(q), g)
            or model.graph.conflicts(p, model.path(q), g)
            for j, q in live.items()
        ):
            continue
        live[i] = candidate
        protected.append(i)
    return (
        [live[i] for i in sorted(live)],
        [e for e in edits if e["action"] != "remove" or e["slot"] not in protected],
        protected,
    )


def previous(k, r):
    d, e, info = ends.packet(k, r)
    cfg = ends.card()
    lines, edits, veto = ends.protect(d, e, info, cfg["options"][cfg["selected"]])
    return d, lines, edits, veto


def dev(job):
    cv2.setNumThreads(1)
    k, r = job
    if not (
        k == "tune"
        or k in ("ch-train", "ch-extra", "ch-compound-dev", "ch-gate-dev", "ch-attachment-dev")
    ):
        raise ValueError("Expected a development roof")
    d, lines, edits, _ = previous(k, r)
    ev = evidence(fit.pack(k, r))
    marks = fit.field.labels(k, r)
    cache = {}
    scores = {}
    pairs = []
    base = d["base"]
    # Remove both existing folds in each coextensive pair as a controlled stress test.
    # The pair choice is blind to its marks. Every other line on the roof stays in place.
    if k.startswith("ch-"):
        for i, j in zip(*np.where(np.triu(ev[1], 1)), strict=True):
            pairs.append(
                [
                    dict(action="remove", slot=t, replaces=[t], before=[base[t]], after=None)
                    for t in (int(i), int(j))
                ]
            )
    challenge = {}

    def score(pred):
        key = json.dumps(pred, sort_keys=True)
        if key not in cache:
            cache[key] = ends.moves.first.score(marks, k.startswith("ch-"), pred, d["g"])[1]
        return cache[key]

    for label, thresholds in OPTIONS.items():
        scores[label] = score(select(base, edits, d["g"], ev, thresholds)[0] if edits else lines)
        challenge[label] = ends.moves.first.accumulated(
            score(select(base, trial, d["g"], ev, thresholds)[0]) for trial in pairs
        )
    return ("survey" if k.startswith("ch-") else "native"), scores, challenge, len(pairs)


def calibrate():
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(dev, roofs.roster()["dev"], chunksize=2))
    totals = {
        scope: {
            n: ends.moves.first.accumulated(v[n] for s, v, _, _ in rows if scope == s)
            for n in OPTIONS
        }
        for scope in ("native", "survey")
    }

    stress = {
        n: ends.moves.first.accumulated(h[n] for _, _, h, count in rows if count) for n in OPTIONS
    }

    def benefit(t, b):
        return (
            3 * (b["missed"] - t["missed"])
            + 0.25 * (t["coveredM"] - b["coveredM"])
            + 0.4 * (t["full"] - b["full"])
            - 0.7 * (t["confirmedFalse"] - b["confirmedFalse"])
        )

    def rank(label):
        # A real crease may be represented by two nearby traces. Prefer recall and full length,
        # while charging for every unsupported restored fold on the complete survey.
        scores = []
        for k in ("survey", "native"):
            t = totals[k][label]
            b = totals[k]["unchanged"]
            scores.append(benefit(t, b))
        return (
            round(sum(scores), 6),
            round(benefit(stress[label], stress["unchanged"]), 6),
            sum(OPTIONS[label][:2]),
            not OPTIONS[label][2],
        )

    chosen = max(OPTIONS, key=rank)
    roofs.corpus.save(
        FINAL / "policy.json",
        dict(
            selected=chosen,
            options=OPTIONS,
            totals=totals,
            pairedRemovalStress=stress,
            stressPairs=sum(c for _, _, _, c in rows),
            stressRoofs=sum(bool(c) for _, _, _, c in rows),
            devRoofs=len(rows),
            training=fit.old.sha(FINAL / "training.json"),
            rationale="Select on unmodified development drawings, then on controlled double deletions of existing pairs on separately marked development roofs. Prefer the more selective rule on ties.",
        ),
    )
    print("Selected", chosen, rank(chosen), flush=True)


def card():
    d = read(FINAL / "policy.json")
    if d["training"] != fit.old.sha(FINAL / "training.json"):
        raise ValueError("Crest retention policy and weights differ")
    return d["options"][d["selected"]]


def apply(r, a):
    if json.loads(str(a["base"])) != r["previous"] or str(a["chip"]) != r["chip"]:
        raise ValueError("Crest evidence is from a different native roof")
    ev = evidence(a)
    lines, edits, kept = select(r["previous"], r["edits"], r["g"], ev, card())
    return dict(
        r,
        revised=lines,
        edits=edits,
        retained=[dict(slot=i, line=r["previous"][i], probability=float(ev[0][i])) for i in kept],
    )


def pred(uid):
    base = ends.predict(uid)
    r = next(r for r in roofs.corpus.records(fit.old.parent("corpus.jsonl")) if r["id"] == uid)
    a = fit.pack("predict", r)
    result = apply(
        dict(
            id=uid,
            previous=json.loads(str(a["base"])),
            revised=base["lines"],
            chip=base["chip"],
            g=base["g"],
            edits=base["edits"],
            blocked=base["blocked"],
        ),
        a,
    )
    return dict(
        id=uid,
        lines=result["revised"],
        edits=result["edits"],
        retained=result["retained"],
        chip=result["chip"],
        g=result["g"],
        blocked=result["blocked"],
    )


def new(job):
    cv2.setNumThreads(1)
    k, r = job
    return apply(ends.blind(job), fit.pack(k, r))


def bindings():
    return {
        k: fit.old.sha(FINAL / k)
        for k in (
            "weights.npz",
            "training.json",
            "policy.json",
            "enrollment.json",
            "drawings.jsonl",
        )
    }


def freeze():
    if ends.bindings() != read(ends.FINAL / "seal.json"):
        raise ValueError("Unsealed preceding drawings")
    groups = roofs.roster()
    ix = {r["id"]: (k, r) for k, r in groups["historic"] + groups["fresh"] + ends.new_roofs()}
    original = roofs.corpus.records(ends.FINAL / "drawings.jsonl")
    rows = []
    for r in original:
        if any(e["action"] == "remove" for e in r["edits"]):
            if r["role"] != ix[r["id"]][0]:
                raise ValueError("Wrong evaluation split")
            rows.append(apply(r, fit.pack(*ix[r["id"]])))
        else:
            rows.append(dict(r, retained=[]))
    with ProcessPoolExecutor(7) as pool:
        rows.extend(pool.map(new, new_roofs(), chunksize=2))
    roofs.corpus.jsonl(FINAL / "drawings.jsonl", rows)
    roofs.corpus.save(FINAL / "seal.json", bindings())
    print("Sealed", len(rows), "evaluated roofs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("enroll", "train", "calibrate", "freeze", "score", "predict")
    )
    parser.add_argument("id", nargs="?")
    arg = parser.parse_args()
    if arg.mode == "score":
        if bindings() != read(FINAL / "seal.json"):
            raise ValueError("The held-out drawings are not sealed")
        judge.judge_rows(roofs.corpus.records(FINAL / "drawings.jsonl"), FINAL)
    elif arg.mode == "predict":
        print(json.dumps(pred(arg.id), allow_nan=False))
    else:
        {"enroll": enroll, "train": train, "calibrate": calibrate, "freeze": freeze}[arg.mode]()
