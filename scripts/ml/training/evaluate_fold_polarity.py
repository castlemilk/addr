"""Freeze a one-valley-per-roof automatic trial before grading its proposed endpoints."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import train_fold_polarity as types
from .prepare_parallel_folds import compressed, saved

run = types.trial
OUT = types.OUT
SHAPES = OUT / "polarity-proposal-inputs.json.gz"
DRAW = OUT / "polarity-proposals.json.gz"
SEAL = OUT / "polarity-proposal-seal.json"


def frames():
    ids = run.trial.old.read(types.RESERVED)["tiles"]
    data = {}
    for tile, items in ids.items():
        keep = set(items)
        spec = run.trial.old.read(run.MANIFEST)["tiles"][tile]
        shapes = []
        for uid, _, roof, g, _, _ in run.trial.prior.data.labels.crests.registered_roofs(
            run.DATA, tile, spec
        ):
            if uid in keep:
                shapes.append(
                    dict(
                        id=uid,
                        g=g,
                        ring=list(roof.exterior.coords)[:-1],
                        holes=[list(h.coords)[:-1] for h in roof.interiors],
                    )
                )
        data[tile] = shapes
    compressed(SHAPES, data)


def identity():
    return dict(
        featureModel=run.model.registered(),
        verification=run.digest(types.CARD),
        weights=run.digest(types.WEIGHTS),
        code=run.digest(__file__),
        inputs=run.digest(SHAPES),
        reservation=run.digest(types.RESERVED),
    )


def add(im, roof, g, graph, weights, threshold):
    options = [
        q
        for q in graph["wingReview"]
        if q["kind"] == "valley" or q.get("source") == "checkAdjacentCrestOrValley"
    ]
    options = [p for p in options if np.linalg.norm(np.diff(p["points"], axis=0)) * g >= 4.0]
    if not options:
        return []
    points = [q["points"] for q in options]
    seen = np.asarray([p["points"] for p in graph["lines"]]).reshape(-1, 2, 2)
    score = types.probabilities(types.model.features(im, roof, g, points), weights)
    for i in np.argsort(-score, kind="stable"):
        if score[i] < threshold:
            break
        p = np.asarray(points[i])
        if not run.model.trial.parent.coincide(p, seen, g):
            return [
                {
                    **options[i],
                    "id": "polarity-" + options[i]["id"],
                    "kind": "valley",
                    "source": "experimentalFoldPolarity",
                    "score": round(float(score[i]), 5),
                }
            ]
    return []


def draw(key):
    if key == "human":
        inputs = run.trial.prior.frames(("human", "Mooroolbark", ""))
    else:
        inputs = run.roster.frames(
            "Bern", key, folder=run.DATA, manifest=run.MANIFEST, swiss_shapes=SHAPES
        )
    reg = run.trial.old.read(types.CARD)
    w = dict(np.load(types.WEIGHTS, allow_pickle=False))
    rows = []
    if reg["code"] != run.digest(types.model.__file__) or reg["weights"] != run.digest(
        types.WEIGHTS
    ):
        raise ValueError("Fold-type weights changed")
    for uid, im, roof, g in inputs:
        graph = run.model.predict(im, roof, g)
        new = add(im, roof, g, graph, w, reg["threshold"])
        rows.append(
            dict(
                id=uid,
                tile=key,
                g=g,
                input=run.trial.old.data.cases.data.input_hash(im, roof, g),
                before=graph["lines"],
                additional=new,
            )
        )
    return rows


def measure(r, truth, complete):
    base = r["before"]
    g = r["g"]
    scores = {}
    marks = [
        (k, (np.asarray(p) * g).tolist()) for k in ("ridge", "hip", "valley") for p in truth[k]
    ]
    for v, ls in (("before", base), ("after", [*base, *r["additional"]])):
        pred = [(np.asarray(p["points"]) * g).tolist() for p in ls if p["kind"] == "valley"]
        vals = run.trial.old.human.compare(marks, pred, complete)
        scores[v] = {
            m: vals[m]
            for m in (
                "marked",
                "matched",
                "missed",
                "confirmedFalsePositives",
                "unresolved",
                "markedM",
                "matchedM",
            )
        }
    return dict(id=r["id"], **scores)


def grade(key):
    rows = {r["id"]: r for r in saved(DRAW) if r["tile"] == key}
    result = []
    if key == "human":
        from .audit_roof_face_candidates import references

        checked = {
            obj["id"]: complete
            for _, _, obj, _, complete, _ in run.trial.old.human.human_cases(Path("data"))
        }
        for uid, _, _, _, truth in references(("human", "Mooroolbark", "")):
            result.append(measure(rows[uid], truth, checked[uid]))
    else:
        spec = run.trial.old.read(run.MANIFEST)["tiles"][key]
        for uid, im, roof, g, shift, tri in run.trial.prior.data.labels.crests.registered_roofs(
            run.DATA, key, spec
        ):
            if uid in rows:
                if rows[uid]["input"] != run.trial.old.data.cases.data.input_hash(im, roof, g):
                    raise ValueError("Test inputs differ")
                result.append(
                    measure(rows[uid], run.trial.prior.data.labels.swiss_lines(tri, g, shift), True)
                )
    return key, result


def main():
    if not SHAPES.exists():
        frames()
    keys = ["human", *run.TILES]
    with ProcessPoolExecutor(5, initializer=run.trial.development.init) as ex:
        if not SEAL.exists():
            rows = [r for b in ex.map(draw, keys) for r in b]
            expected = {q["id"] for group in saved(SHAPES).values() for q in group}
            if expected != {r["id"] for r in rows if r["tile"] != "human"}:
                raise ValueError("Candidates missing for a reserved roof")
            compressed(DRAW, rows)
            run.atomic_json(SEAL, {**identity(), "drawings": run.digest(DRAW)})
        if run.trial.old.read(SEAL) != {**identity(), "drawings": run.digest(DRAW)}:
            raise ValueError("Candidate drawings changed")
        scores = dict(ex.map(grade, keys))
    panels = {}
    for title, block in (
        ("Mooroolbark", scores.pop("human")),
        ("separate Swiss buildings", [r for b in scores.values() for r in b]),
    ):
        panels[title] = {
            "roofs": len(block),
            **{
                v: {k: round(sum(r[v][k] for r in block), 4) for k in block[0][v]}
                for v in ("before", "after")
            },
        }
    run.atomic_json(
        OUT / "polarity-proposal-results.json", dict(seal=run.digest(SEAL), panels=panels)
    )
    print(panels, flush=True)


if __name__ == "__main__":
    main()
