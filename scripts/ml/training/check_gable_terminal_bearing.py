"""Replay the bearing correction and compare each drawing with the first frozen endpoint run."""

from .. import roof_gable_terminal_bearing as model
from ..scene_training import atomic_json
from . import evaluate_surveyed_endpoints as base
from .prepare_parallel_folds import compressed, saved

CHANGED = base.data.OUT / "terminal-drawings.json.gz"
SEAL = base.data.OUT / "terminal-seal.json"
ROWS = base.data.OUT / "final-per-roof.json.gz"
SCORES = base.data.OUT / "final-results.json"


def main():
    card = dict(
        version=model.VERSION,
        parent=base.digest(base.model.REGISTRATION),
        code=base.digest(model.__file__),
    )
    if model.REGISTRATION.exists() and base.bench.read(model.REGISTRATION) != card:
        raise ValueError("Terminal bearing registration changed")
    atomic_json(model.REGISTRATION, card)
    drawings, old, fresh, _ = base.sources()
    delta = {}
    for uid, r in drawings.items():
        tiers = {t: r[t]["v25"] for t in base.previous.TIERS}
        if not any(
            e["method"] == "gable_step"
            for t in tiers.values()
            for e in t["endpointCompletionEdits"]
        ):
            continue
        dataset = base.data if r["group"] == "fresh" else base.data.previous
        photo, roof, g, b, orig = dataset.inputs(uid)
        early = base.bench.raw.points(uid, b, g, register=dataset.EARLY)
        parent = dict(
            **tiers["automatic"],
            reviewCrests=tiers["review"],
            version=base.model.VERSION,
            checkpointSha256=card["parent"],
        )
        graph = model.apply(photo, roof, g, parent, early, orig)
        changes = {}
        for t in base.previous.TIERS:
            out = graph if t == "automatic" else graph["reviewCrests"]
            proposal = {k: out[k] for k in tiers[t]}
            if proposal != tiers[t]:
                changes[t] = proposal
        if changes:
            delta[uid] = changes
    compressed(CHANGED, delta)
    identity = dict(
        parentDrawings=base.digest(base.SEAL),
        model=base.digest(model.REGISTRATION),
        changedDrawings=base.digest(CHANGED),
    )
    if SEAL.exists() and base.bench.read(SEAL) != identity:
        raise ValueError("Terminal bearing drawings changed")
    atomic_json(SEAL, identity)
    rows = saved(base.PER_ROOF)
    if base.digest(base.PER_ROOF) != base.bench.read(base.TOTAL)["perRoof"]:
        raise ValueError("The original evaluation changed")
    for r in rows:
        uid = r["id"]
        for t, layer in delta.get(uid, {}).items():
            dataset = base.data if r["group"] == "fresh" else base.data.previous
            b = dataset.roster()[1][uid]["bounds"]
            ref = (fresh if r["group"] == "fresh" else old)[uid]
            g = ref["g"]
            cloud = base.bench.later.points(
                uid,
                b,
                g,
                register=base.data.TEST_LATE if r["group"] == "fresh" else base.data.previous.LATE,
            )
            joins = [j for j in ref["physicalJoins"] if j["verified"]]
            judge = base.previous.surface.Judge(cloud, g, joins)
            refs = {
                **ref["refs"],
                "valley": [q for q in ref["refs"]["valley"] if judge.verify(q)["accepted"]],
            }
            result = base.measure(layer["lines"], refs, judge, joins, g)
            result["edits"] = base.audit_edits(layer, refs, joins, g, judge)
            r[t]["v25"] = result
    groups = dict(
        diagnostic=[r for r in rows if r["id"] in base.TARGETS],
        other118=[r for r in rows if r["group"] == "replay" and r["id"] not in base.TARGETS],
        replay120=[r for r in rows if r["group"] == "replay"],
        fresh32=[r for r in rows if r["group"] == "fresh"],
        heldout150=[r for r in rows if r["id"] not in base.TARGETS],
    )
    totals = {k: base.summary(group) for k, group in groups.items()}
    for grp in totals.values():
        for tier in base.previous.TIERS:
            grp[tier]["v25.1"] = grp[tier].pop("v25")
    for r in rows:
        for tier in base.previous.TIERS:
            r[tier]["v25.1"] = r[tier].pop("v25")
    compressed(ROWS, rows)
    atomic_json(
        SCORES,
        dict(
            sets=totals,
            perRoof=base.digest(ROWS),
            first=base.digest(base.TOTAL),
            seal=base.digest(SEAL),
            changedIds=sorted(delta),
            changedTiers={u: sorted(changes) for u, changes in delta.items()},
        ),
    )
    print("Bearing changes", sorted(delta), "of", len(rows), "roofs")


if __name__ == "__main__":
    main()
