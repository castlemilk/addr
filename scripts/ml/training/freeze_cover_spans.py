"""Make paired predictions on held-out roofs without loading any surveyed answers."""

import json
from pathlib import Path

from shapely import Polygon

from .. import roof_cover_spans as model
from . import reserve_cover_spans as reserve
from . import train_cover_spans as train
from .reserve_cover_spans import (
    NAME,
    OUT,
    PIN,
    REPLAY,
    check_parent,
    data,
    digest,
    jobs,
    old,
    read,
    write,
)
from .train_cover_spans import collect, raw

GROUPS = (REPLAY, NAME)
TRACKS = (*model.MODES, "review")
LOCK = OUT / "locked.json"


def manifest():
    modules = (
        reserve,
        train,
        collect,
        raw,
        model,
        model.search,
        model.parent,
        model.search.runs,
        model.search.runs.wall,
        model.search.planes,
    )
    return dict(
        parent=PIN,
        sources={m.__name__: digest(Path(m.__file__)) for m in modules},
        driver=digest(Path(__file__)),
        judge=digest(Path(__file__).with_name("score_cover_spans.py")),
        artifacts={
            f: digest(OUT / f)
            for f in [
                "allocation.json",
                "reserve.json",
                "sources.json",
                "fit.json",
                "spans.npz",
                "splits.json",
                "archive-gaps.json",
                *(g + ".json" for g in GROUPS),
            ]
        },
        inputs={
            g: [
                [
                    j[1],
                    j[2],
                    j[-1].get("sha256"),
                    digest(collect.file(j)),
                    digest(raw.file(j)) if g != "fit" else None,
                ]
                for j in jobs(g)
            ]
            for g in (*data.DEV, *GROUPS)
        },
    )


def verify():
    check_parent()
    if read(LOCK) != manifest():
        raise ValueError("Different locked inputs or predictions")


def tag(out, base):
    q = model.footprint(out)
    if (out or {}).get("spanReview"):
        if q or not model.footprint(base):
            raise ValueError("Invalid abstention")
        return "gap"
    if q and q.get("source") == model.SOURCE:
        if not q["review"] or q["confirmed"] or out.get("accepted") or model.footprint(base):
            raise ValueError("Changed an existing decision")
        return "add"
    if q != model.footprint(base):
        raise ValueError("Unexplained revision")
    return "keep"


def run(group, models, extra, seen):
    base, weights, cut = models
    rows = []
    sources = []
    for j in jobs(group):
        bank = collect.load(j)
        priors = raw.prior(j)
        scores = model.predict([q for entry in bank for q in entry["options"]], weights)
        index = 0
        for (a, p, rgb, kw), record, before in zip(raw.inputs(j), bank, priors, strict=True):
            if (record["uid"], record["sha"]) != (a["uid"], a["sha"]):
                raise ValueError("Registration mismatch")
            sources.append(a)
            opts = record["options"]
            v = scores[index : index + len(opts)]
            index += len(opts)
            q = model.footprint(before)
            profile = None
            if q:
                profile = model.search.barrier(p, model.search.grid(p, rgb, raw.G, kw), raw.G, q)
            r = dict(
                uid=a["uid"],
                tile=j[1],
                registered=record["registered"],
                profile=profile,
                scores=v.tolist(),
                auto=bool(before and before.get("accepted")),
                released=model.available(before),
                prior=q,
                actions={},
            )
            for track in TRACKS:
                mode = "combined" if track == "review" else track
                limit = extra if track == "review" else cut
                out = model.route(before, opts, v, limit, profile, mode)
                action = tag(out, before)
                r["actions"][track] = action
                if action == "keep":
                    continue
                change = model.footprint(out)
                if change:
                    if any(
                        Polygon(change["part"]).distance(other) * raw.G <= 1.25
                        for other in kw["neighbours"]
                    ):
                        raise ValueError("Mapped neighbour")
                    r[track] = change
                # Compare each changed final outline with a clean, single-roof inference.
                if track in ("combined", "review"):
                    live = model.propose(p, rgb, raw.G, (base, weights, limit), **kw)
                    # The JSON cache has lists where Shapely returns tuples.
                    drawing = json.loads(json.dumps(model.footprint(live), allow_nan=False))
                    if tag(live, before) != action or drawing != change:
                        raise ValueError(("Preview mismatch", a["uid"]))
            rows.append(r)
        if index != len(scores):
            raise ValueError("Incomplete inference")
    old.parent.last.base.first.check_split(sources, seen)
    write(OUT / (group + ".json"), rows)
    counts = dict(
        buildings=len({r["uid"] for r in rows}),
        photos=len({r["sha"] for r in sources}),
        tiles=len({r["tile"] for r in rows}),
        trials=len(rows),
        registered=sum(r["registered"] for r in rows),
    )
    print(group, counts, flush=True)
    return counts


def freeze():
    if LOCK.exists():
        raise ValueError("Preserve the original prediction lock")
    check_parent()
    fit = read(OUT / "fit.json")
    if fit["trainer"] != digest(Path(train.__file__)):
        raise ValueError("Wrong trainer")
    for g in data.DEV:
        if fit["features"][g] != [digest(collect.file(j)) for j in jobs(g)]:
            raise ValueError("Stale features")
    if fit["calibrationParents"] != [digest(raw.file(j)) for j in jobs("validation")]:
        raise ValueError("Different parent")
    seen = {k: set(fit[k]) for k in ("ids", "photos", "tiles")}
    models = model.load()
    counts = {g: run(g, models, fit["experimental"]["cut"], seen) for g in GROUPS}
    write(OUT / "splits.json", dict(groups=counts, overlap=dict(tiles=0, photos=0, buildings=0)))
    with LOCK.open("x") as f:
        json.dump(manifest(), f, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    freeze()
