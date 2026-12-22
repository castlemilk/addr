"""Backtest the final decision. Freeze both predictions before reading reference geometry."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2

from .. import roof_eave_choice as model
from .. import roof_eave_registration as registration
from . import check_eave_junctions as archive
from . import check_eave_strips as previous
from .eave_choice_samples import OUT, WORK, load, read, stream, verify
from .predict_shadow_eaves import digest, write


def predict(row):
    cv2.setNumThreads(1)
    first = previous.predict(row)
    if first.get("baseline"):
        return first, first, first
    g = row["metresPerPixel"]
    photo = previous.image(row)
    roof = previous.footprint(row["eave"])
    before, after = model.compare(photo, roof, g, first["proposal"])
    return first, before, after


def run(groups, file):
    outputs = {}
    with ProcessPoolExecutor(4) as pool:
        for name, rows in groups.items():
            outputs[name] = {
                r["id"]: p for r, p in zip(rows, pool.map(predict, rows, chunksize=14), strict=True)
            }
            print(
                name,
                len(rows),
                sum(b["proposal"] != c["proposal"] for a, b, c in outputs[name].values()),
                flush=True,
            )
    write(WORK / file, outputs)
    return outputs


def prior():
    groups = archive.checked_inputs()
    trial = run(groups, "archive.json")
    verify(archive.OUT / "lock.json", archive.LOCK)
    baseline = {k: {uid: pair[:2] for uid, pair in table.items()} for k, table in trial.items()}
    archive.check_predictions(
        archive.decisions(baseline), read(archive.OUT / "lock.json")["decisions"]
    )
    return groups, trial


def test_inputs():
    data = load()
    groups = {"test": data["fresh"], "cities": data["cities"]}
    verify(OUT / "local.json", "1de8203c5192b6a7656b98639f16c1a785aaffa0a115e0ba12947c3d353e3b93")
    for kind in ("inputs", "labels"):
        verify(OUT / ("local-" + kind + ".json"), read(OUT / "local.json")[kind])
    groups["local"] = read(OUT / "local-inputs.json")
    return groups


def unseen():
    groups = test_inputs()
    return groups, run(groups, "test.json")


def needs_inward_edit(roof, target, g):
    excess = roof.difference(target.buffer(0.25 / g))
    return any(part.area * g * g >= 2 for part in getattr(excess, "geoms", [excess]))


def local_grade(r, z, b):
    """Human polygons mark outline differences, not roof levels.

    Count one substantial inward edit per roof if there is a connected patch
    of at least 2 m² outside a 25 cm tolerance. Measure IoU on the exact edits.
    """
    if r["id"] != z["id"] or r["image"]["sha256"] != z["photo"]:
        raise ValueError("Unbound human edit")
    target = previous.footprint(z)
    roof = previous.footprint(r["eave"])
    g = r["metresPerPixel"]
    needs = needs_inward_edit(roof, target, g)
    p = b["proposal"]
    result = previous.footprint(b.get("baseline", r["eave"]))
    if p:
        result = previous.footprint(p["upper"])
        lower = previous.footprint(p["lower"])
        if (
            not p["reviewOnly"]
            or result.intersection(lower).area * g * g > 1e-6
            or result.union(lower).symmetric_difference(roof).area * g * g > 1e-6
        ):
            raise ValueError("Bad local partition")
    base = previous.measure(roof, target, g)
    actual = previous.measure(result, target, g)
    changed = bool(p or b.get("baseline"))
    success = (
        changed
        and needs
        and actual["lost"] <= base["lost"] + 1e-6
        and actual["overlap"] > base["overlap"]
        and base["excess"] - actual["excess"] >= 2
    )
    outcome = (
        "unchanged"
        if not changed
        else "improved"
        if success
        else "upper loss"
        if actual["lost"] > base["lost"] + 1e-6
        else "no gain"
    )
    return dict(
        role="separate" if needs else "intact",
        dark=False,
        reason=b["reason"],
        outcome=outcome,
        before=base,
        after=actual,
        candidate=bool(b["candidates"]),
        group=z["group"],
        status=z["status"],
    )


def evaluate(groups, outputs):
    tables = {}
    for name, rows in groups.items():
        if name == "local":
            labels = {z["id"]: z for z in read(OUT / "local-labels.json")}
        elif name in ("test", "cities"):
            part = "fresh" if name == "test" else "cities"
            labels = {z["id"]: z for z in stream(OUT / (part + "-labels.jsonl.gz"))}
        else:
            labels = archive.references(name)
        if not {r["id"] for r in rows} == outputs[name].keys() == labels.keys() or len(
            labels
        ) != len(rows):
            raise ValueError("Wrong test population")
        grade = local_grade if name == "local" else previous.grade
        tables[name] = {
            r["id"]: [grade(r, labels[r["id"]], p) for p in outputs[name][r["id"]]] for r in rows
        }
    return tables


def pools(tables):
    pools = {}
    if "audit" in tables:
        import csv

        with (archive.OUT / "rank-audit.csv").open() as file:
            focus = {
                r["roof"]
                for r in csv.DictReader(file)
                if r["cohort"] == "skipped"
                and r["outcome"] == "unchanged"
                and r["new_first_useful_rank"] == "1"
            }
        old = {
            u: p
            for k, v in tables.items()
            if k not in ("local", "test", "cities")
            for u, p in v.items()
        }
        pools["archive"] = old
        pools["ranked"] = {uid: old[uid] for uid in sorted(focus)}
        pools["lost"] = {
            uid: p
            for uid, p in old.items()
            if p[0]["outcome"] == "improved" and p[1]["outcome"] == "unchanged"
        }
        if len(pools["ranked"]) != 21 or len(pools["lost"]) != 10:
            raise ValueError("Different failure list")
    if "local" in tables:
        pools["test"] = tables["test"]
        pools["cities"] = tables["cities"]
        pools["fresh"] = {**tables["test"], **tables["cities"]}
        for t in ("edited", "accepted"):
            pools[t] = {uid: p for uid, p in tables["local"].items() if p[1]["group"] == t}
    return pools


def summaries(tables):
    return {
        name: {
            k: archive.summary([v[i] for v in records.values()])
            for k, i in [("before", 1), ("after", 2)]
        }
        for name, records in pools(tables).items()
    }


def alignment(groups, predictions):
    """Independently propose a photo placement. Never move the scored eave."""
    verify(previous.OUT / "lock.json", previous.LOCK)
    peers = read(previous.OUT / "lock.json")["predictions"]["peers"]
    moves = {}
    for name in ("confirmation", "audit"):
        for r in groups[name]:
            uid = r["id"]
            if uid not in peers:
                continue
            proposed = predictions[name][uid][-1]["proposal"]
            if not proposed:
                continue
            source = peers[uid]["source"]
            photos = [previous.image(r), previous.image(dict(r, image=source))]
            upper = previous.footprint(proposed["upper"])
            shift = registration.paired(upper, photos, r["metresPerPixel"])
            if shift:
                moves[uid] = dict(
                    photos=[r["image"]["sha256"], source["sha256"]],
                    metresPerPixel=r["metresPerPixel"],
                    original=proposed["upper"],
                    display=shift,
                )
    return json.loads(json.dumps(moves, allow_nan=False))


def snapshot(predictions, tables, moves):
    return dict(
        card=digest(model.MODEL.with_suffix(".json")),
        decisions=archive.decisions(predictions),
        summary=summaries(tables),
        alignment=moves,
    )


def blockers(tables):
    # The older gate expects the two results in its first two slots.
    return archive.blockers(
        {name: {uid: (b, c, a) for uid, (a, b, c) in rows.items()} for name, rows in tables.items()}
    )


LOCK = "99a5509abb5e932c32ec1eb1956b6722f466cd8949a74ce7f1a6c3b2741da58f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Refuse any unresolved split, damaging cut, or lost improvement.",
    )
    args = parser.parse_args()
    verify(OUT / "lock.json", LOCK)
    lock = read(OUT / "lock.json")
    verify(model.MODEL.with_suffix(".json"), lock["card"])
    verify(archive.OUT / "lock.json", archive.LOCK)
    verify(model.junctions.MODEL.with_suffix(".json"), read(archive.OUT / "lock.json")["card"])
    groups, predictions = prior()
    extra, inputs = unseen()
    groups.update(extra)
    predictions.update(inputs)
    moves = alignment(groups, predictions)
    tables = evaluate(groups, predictions)
    result = snapshot(predictions, tables, moves)
    archive.check_predictions(result["decisions"], lock["decisions"])
    if result != lock:
        raise ValueError("Changed scores or photo alignment")
    held = blockers(tables)
    for name, pair in result["summary"].items():
        print(name, pair["before"]["graded"], "to", pair["after"]["graded"])
    write(WORK / "completed.json", dict(stats=tables, summary=result["summary"]))
    print(len(moves), "photo alignment suggestions.", len(held), "splits require review.")
    if args.require_clean and held:
        raise SystemExit("Review required before automatic changes")


if __name__ == "__main__":
    main()
