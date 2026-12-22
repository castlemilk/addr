"""Lock four matched footprint tracks without loading held-out survey labels."""

import json
from pathlib import Path

from shapely import Polygon, from_wkt

from . import reserve_cover_contact as reserve
from . import train_cover_contact as train
from .reserve_cover_contact import NAME, OUT, PIN, bank, data, jobs, parent, read, write
from .train_cover_contact import baseline, model, profiles

LOCK = OUT / "locked.json"
MODES = ("before", "relaxed", "contact", "corroborated")
GROUPS = (NAME, *parent.GROUPS)
digest = bank.digest


def plan(g):
    if g == NAME:
        return {}
    first, second = parent.inputs(g)
    changes = read(parent.OUT / (g + ".json"))
    return {
        k: r.get("change") or parent.previous(first, second, k)
        for k, r in ((k, changes.get(k, {})) for k in set(first) | set(second) | set(changes))
    }


def footprint(result):
    if not result:
        return None
    return result.get("accepted") or result.get("footprintReview") or result.get("wallReview")


def observations(j):
    items = list(train.rows(j))
    choices = [v for _, opts, _ in items for v in opts]
    return items, choices


def draw(g, models, seen):
    old = plan(g)
    queries = read(parent.OUT / (g + ".json")) if g != NAME else {}
    changes = {}
    sources = []
    for j in jobs(g):
        batch, rows = observations(j)
        scores = model.score(rows, models)
        src, near, folder = data.inputs(j)
        direct = train.prior(j) if g == NAME else None
        offset = 0
        raster = None
        for i, ((r, opts, _), a) in enumerate(zip(batch, src, strict=True)):
            k = str(len(sources))
            uid = a["uid"]
            if not (a["sha"] == r["sha"] and uid == r["uid"] and a["tile"] == j[1]):
                raise ValueError("Different input")
            sources.append(a)
            prior = direct[i] if direct is not None else {"accepted": old.get(k)}
            if direct is None and (q := queries.get(k, {}).get("query")):
                prior["sectionReview"] = q
            before = footprint(prior)
            entry = dict(uid=uid)
            if g == NAME:
                if before:
                    entry["before"] = before
                if prior and prior.get("accepted"):
                    entry["automatic"] = True
                if prior and prior.get("sectionReview"):
                    entry["question"] = True
            v = scores[offset : offset + len(opts)]
            offset += len(opts)
            if opts and not before:
                entry["reasons"] = [model.blocked(*z) for z in opts]
                entry["scores"] = v.tolist()
                # For replay we do not know all previous abstention reasons.
                # Check every possible change through the full live decision.
                selected = {
                    mode: model.decide(opts, v, prior, models, mode) for mode in MODES[1:]
                }
                for mode, index in selected.items():
                    if index is None:
                        continue
                    if raster is None:
                        raster = data.raster(j[-1])
                        raw = data.collected(j)
                    rgb = baseline.photo(a, folder)
                    if raw[i]["uid"] != uid:
                        raise ValueError("Misaligned crop")
                    live = (
                        model.propose(
                            from_wkt(a["p"]),
                            rgb,
                            data.G,
                            models,
                            mode=mode,
                            surface=raster,
                            origin=raw[i]["origin"],
                            neighbours=near[uid],
                        )
                        or {}
                    )
                    change = live.get("footprintReview") or {}
                    if change.get("source") != model.SOURCE:
                        if g == NAME:
                            raise ValueError(("Different baseline decision", k, mode))
                        entry.setdefault("deferred", []).append(mode)
                        continue
                    if (
                        live.get("accepted")
                        or live.get("sectionReview")
                        or change["confirmed"]
                        or not change["review"]
                    ):
                        raise ValueError("Unsafe release")
                    if any(
                        Polygon(change["part"]).distance(n) * data.G <= 1.25 for n in near[uid]
                    ):
                        raise ValueError("Neighbour reached")
                    if not any(q["part"] == change["part"] for q, _, _ in opts):
                        raise ValueError("New geometry")
                    if g == NAME and change["part"] != opts[index][0]["part"]:
                        raise ValueError("Different live selection")
                    entry[mode] = change
            if len(entry) > 1:
                changes[k] = entry
        if offset != len(scores):
            raise ValueError("Incomplete batch")
    parent.last.base.first.check_split(sources, seen)
    write(OUT / (g + ".json"), changes)
    print(
        g, len(sources), *(sum(m in r for r in changes.values()) for m in MODES[1:]), flush=True
    )
    return dict(
        buildings=len({r["uid"] for r in sources}),
        trials=len(sources),
        photos=len({r["sha"] for r in sources}),
        tiles=sorted({r["tile"] for r in sources}),
    )


def stamp():
    modules = (reserve, train, model, profiles, model.profiles, baseline, parent.last)
    return dict(
        parent=PIN,
        versions={m.__name__: digest(Path(m.__file__)) for m in modules},
        driver=digest(Path(__file__)),
        scorer=digest(Path(__file__).with_name("score_cover_contact.py")),
        allocation=digest(OUT / "allocation.json"),
        splits=digest(OUT / "splits.json"),
        fit=digest(OUT / "fit.json"),
        weights=digest(OUT / "contact.npz"),
        comparator=digest(OUT / "unaugmented.npz"),
        sources=[digest(OUT / f) for f in ("reserve.json", "sources.json", "surfaces.json")],
        baseline=[digest(baseline.path(j)) for j in jobs(NAME)],
        banks={
            g: [
                [
                    digest(profiles.path(j)),
                    digest(bank.path(j)),
                    digest(parent.images.path(j)),
                    j[2][1],
                    j[2][2],
                    j[-1].get("sha256"),
                ]
                for j in jobs(g)
            ]
            for g in GROUPS
        },
        outputs={g: digest(OUT / (g + ".json")) for g in GROUPS},
    )


def verify():
    reserve.verify_parent()
    if read(LOCK) != stamp():
        raise ValueError("Frozen trial changed")


def freeze():
    if LOCK.exists():
        raise ValueError("Already sealed")
    reserve.verify_parent()
    for name in ("reserve.json", "sources.json", "surfaces.json"):
        file = reserve.outer.DEST / NAME / name
        (OUT / name).write_bytes(file.read_bytes())
    models = model.load()
    fit = read(OUT / "fit.json")
    if fit["trainer"] != digest(Path(train.__file__)):
        raise ValueError("Trainer changed")
    for g in data.DEV:
        if fit["trainingDigest"][g] != [digest(profiles.path(j)) for j in jobs(g)]:
            raise ValueError("Training evidence changed")
    seen = {k: set(fit[k]) for k in ("ids", "photos", "tiles")}
    counts = {g: draw(g, models, seen) for g in GROUPS}
    write(
        OUT / "splits.json",
        dict(
            fit=fit["fit"],
            validation=fit["validation"],
            evaluation=counts,
            intersections=dict(tiles=0, ids=0, photos=0),
        ),
    )
    with LOCK.open("x") as file:
        json.dump(stamp(), file, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    freeze()
