"""Replay the bearing and eave refinements against the locked drawings and survey references."""

from .. import roof_gable_crest_alignment as alignment
from .. import roof_gable_eaves as eaves
from ..scene_training import atomic_json
from . import evaluate_offset_gable_steps as first

panel = first.panel
CHANGES = panel.OUT / "crest-refinements.json.gz"
EAVES = panel.OUT / "eave-refinements.json.gz"
ROWS = panel.OUT / "final-per-roof.json.gz"
SCORES = panel.OUT / "final-results.json"
SEAL = panel.OUT / "crest-seal.json"
EAVE_SEAL = panel.OUT / "eave-seal.json"
VERSIONS = (*first.VERSIONS, "v26.1", "v26.2")


def combine(old, new):
    return {
        uid: {**old.get(uid, {}), **new.get(uid, {})} for uid in sorted(old.keys() | new.keys())
    }


def current_drawings():
    return combine(combine(first.saved(first.CHANGES), first.saved(CHANGES)), first.saved(EAVES))


def refine(model, source, prior_seal, dest, seal_path, edits_field, fields):
    identity = dict(
        version=model.VERSION,
        parent=first.digest(model.parent.REGISTRATION),
        code=first.digest(model.__file__),
    )
    if model.REGISTRATION.is_file() and first.read(model.REGISTRATION) != identity:
        raise ValueError("Refinement source changed")
    atomic_json(model.REGISTRATION, identity)
    changes = {}
    for uid, tiers in source.items():
        ds = first.inputs_for(uid)
        photo, roof, g, b, native = ds.inputs(uid)
        earlier = first.ev.bench.raw.points(uid, b, g, register=ds.EARLY)
        baseline = first.baseline(uid)
        a = tiers.get("automatic", baseline["automatic"])
        r = tiers.get("review", baseline["review"])
        graph = dict(
            **a, reviewCrests=r, version=model.parent.VERSION, checkpointSha256=identity["parent"]
        )
        current = model.apply(photo, roof, g, graph, earlier, native)
        for key, layer in [("automatic", current), ("review", current["reviewCrests"])]:
            if layer[edits_field]:
                keep = changes.setdefault(uid, {})
                keep[key] = {k: layer.get(k, []) for k in fields}
                for edit in layer["offsetGableEdits"]:
                    for ridge, tip in zip(edit["ridges"], edit["edge"], strict=True):
                        if not any(r["id"] == ridge and tip in r["points"] for r in layer["lines"]):
                            raise ValueError("Detached gable endpoint")
    first.compressed(dest, changes)
    seal = dict(
        parent=first.digest(prior_seal),
        model=first.digest(model.REGISTRATION),
        changes=first.digest(dest),
    )
    if seal_path.exists() and first.read(seal_path) != seal:
        raise ValueError("Refinement drawings changed")
    atomic_json(seal_path, seal)
    return changes


def main():
    prior = first.saved(first.CHANGES)
    fields = [*first.FIELDS, "offsetGableEdits", "gableCrestRefinements"]
    crest = refine(alignment, prior, first.SEAL, CHANGES, SEAL, "gableCrestRefinements", fields)
    combined = combine(prior, crest)
    edge = refine(
        eaves, combined, SEAL, EAVES, EAVE_SEAL, "gableEaveEdits", [*fields, "gableEaveEdits"]
    )
    if first.read(first.RESULTS)["perRoof"] != first.digest(first.PER_ROOF) or first.read(
        first.RESULTS
    )["references"] != first.digest(first.REFERENCES):
        raise ValueError("Original sealed comparison changed")
    rows = first.saved(first.PER_ROOF)
    for r in rows:
        uid = r["id"]
        previous = "v26"
        for version, delta in [("v26.1", crest), ("v26.2", edge)]:
            measured = (
                first.measure(uid, {uid: {**combined.get(uid, {}), **delta[uid]}})
                if uid in delta
                else None
            )
            for t in first.tiers:
                r[t][version] = r[t][previous] if measured is None else measured[t]["v26"]
            previous = version
    first.compressed(ROWS, rows)
    totals = first.aggregate(rows, VERSIONS)
    atomic_json(
        SCORES,
        dict(
            sets=totals,
            seal=first.digest(EAVE_SEAL),
            originalScore=first.digest(first.RESULTS),
            perRoof=first.digest(ROWS),
            crestChanges=sorted(crest),
            eaveChanges=sorted(edge),
        ),
    )
    first.write_csv(rows, VERSIONS, panel.OUT / "per-roof.csv")
    for name, group in totals.items():
        print(
            name,
            [
                (
                    v,
                    [
                        round(group["automatic"][v][k], 2)
                        for k in ("false", "missed", "ridgeM", "ridgeFalse", "ridgeMissed")
                    ],
                )
                for v in VERSIONS
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
