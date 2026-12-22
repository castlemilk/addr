"""Replay every eligible side. Reference polygons stay on the scoring side."""

import argparse
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt, set_precision
from shapely.affinity import translate
from shapely.geometry import Polygon

from ..roof_turn_selection import candidates
from .check_roof_turns import archive, groups, key, whole_roof
from .check_step_chain import measure, totals
from .replay_roof_turns import base
from .train_turn_selection import (
    OUT,
    PREV,
    WORK,
    device,
    digest,
    profile_net,
    read,
    roster,
    split_check,
    survey,
    weights,
    write,
)


def scan(stream):
    cv2.setNumThreads(1)
    dev = device()
    first = profile_net().to(dev)
    second = weights().to(dev)
    while group := list(islice(stream, 24)):
        ids, batch = zip(*group, strict=True)
        yield from zip(ids, candidates(batch, first, second), strict=True)


def targets():
    current = read(PREV / "challenge.json")
    if (
        current["source"] != digest(PREV / "model.json")
        or current["selector"] != digest(PREV / "selector.json")
        or current["earlier"] != digest(PREV.parent / "challenge.json")
    ):
        raise ValueError("Changed baseline")
    for (row, p), trial in zip(archive(), current["trials"], strict=True):
        if key(row) != key(trial):
            raise ValueError("Wrong baseline order")
        yield row, p, trial


def challenge():
    for i, (row, parent, old) in enumerate(targets()):
        if row["protected"] or row["previous"] or parent["outline"] or old["outline"]:
            continue
        path = Path(row["image"]["path"])
        if digest(path) != row["image"]["sha256"]:
            raise ValueError("Changed aerial")
        yield str(i), (from_wkt(row["old"]), cv2.imread(str(path))[:, :, ::-1].copy(), row["g"])


def local():
    excluded = base.splits()
    source = read(base.PREV / "predictions.json")
    inputs = read(base.ASSOCIATION / "predictions.json")
    pred = read(PREV / "predictions.json")
    if (
        pred["model"] != digest(PREV / "model.json")
        or pred["selector"] != digest(PREV / "selector.json")
        or pred["base"] != digest(PREV.parent / "predictions.json")
        or inputs["source"] != digest(base.PREV / "predictions.json")
        or inputs["rows"].keys() != source["rows"].keys()
        or len(inputs["rows"]) != pred["rows"]
    ):
        raise ValueError("Changed earlier forecasts")
    for uid, row in inputs["rows"].items():
        r = source["rows"][uid]
        path = base.PREV / r["frame"]["src"]
        origin = row["origin"]
        if uid in excluded or digest(path) != row["source"] or origin != r["frame"]["offset"]:
            raise ValueError("Wrong local photo")
        # Existing shared boundaries, separate levels and prior changes are final.
        if row["parts"] or uid in pred["changes"]:
            continue
        yield (
            uid,
            (
                translate(base.polygon(row["footprint"]), *origin),
                cv2.imread(str(path))[:, :, ::-1].copy(),
                r["g"],
            ),
        )


def controls():
    old = read(PREV / "controls.json")
    if old["model"] != digest(PREV / "model.json"):
        raise ValueError("Changed controls")
    for k in base.GROUPS[2:]:
        count = 0
        for _, row in roster(k):
            data = survey(row)
            if not data or row["reference"]["policy"] not in ("intact", "separate"):
                continue
            p, _, rgb, g, _ = data
            yield k + "/" + row["input"]["id"], (p, rgb, g)
            count += 1
        if count != old["groups"][k]["roofs"] or old["groups"][k]["changes"]:
            raise ValueError("Changed intact cohort")


def perturb():
    from .check_turn_jitter import previous, variants

    data = dict(variants())
    initial = dict(previous((k, (p, rgb, g, (), None)) for k, (p, rgb, g, _) in data.items()))
    for j, (item, (uid, value)) in enumerate(
        zip(read(PREV / "sensitivity.json")["trials"], data.items(), strict=True)
    ):
        if (item["id"], item["vertex"], item["direction"]) != uid:
            raise ValueError("Wrong shift")
        if initial[uid] or item["evidence"]:
            continue
        yield str(j), value[:3]


streams = {"challenge": challenge, "local": local, "controls": controls, "sensitivity": perturb}


def bindings(group):
    return dict(
        splits=split_check(),
        source=digest(PREV / ("predictions.json" if group == "local" else group + ".json")),
        weights=digest(PREV / "returns.npz"),
        selector=digest(PREV / "selector.json"),
        geometry=digest(Path(__file__).parents[1] / "roof_turn_selection.py"),
    )


def prepare(group):
    meta = bindings(group)
    forecasts = {}
    for uid, items in scan(streams[group]()):
        if uid in forecasts:
            raise ValueError("Duplicate roof")
        forecasts[uid] = items
        if len(forecasts) % 500 == 0:
            print(group, len(forecasts))
    print(group, len(forecasts), "scanned", sum(map(len, forecasts.values())), "fits")
    write(WORK / (group + "-fits.json"), dict(bindings=meta, forecasts=forecasts))


def predict(group, model):
    from ..roof_turn_endpoints import finish
    from ..roof_turn_selection import select

    pack = read(WORK / (group + "-fits.json"))
    if pack["bindings"] != bindings(group):
        raise ValueError("Changed candidate source")
    fits = pack["forecasts"]
    shortlisted = {uid for uid, items in fits.items() if select(items, model)}
    chosen = {}
    if shortlisted:
        for uid, (p, rgb, g) in streams[group]():
            if uid not in shortlisted:
                continue
            poly, ev = finish(p, rgb, g, fits[uid], model)
            chosen[uid] = dict(outline=list(poly.exterior.coords), evidence=ev)
        if chosen.keys() != shortlisted:
            raise ValueError("Changed replay stream")
    return dict(
        chosen=chosen,
        scanned=len(fits),
        candidates=sum(map(len, fits.values())),
        base=pack["bindings"]["source"],
        model=digest(OUT / "model.json"),
    )


def predict_all():
    model = read(OUT / "model.json")
    if (
        model["parent"] != digest(PREV / "model.json")
        or model["selector"] != digest(PREV / "selector.json")
        or model["weights"] != digest(PREV / "returns.npz")
        or model["splits"] != split_check()
    ):
        raise ValueError("Stale model")
    for group in streams:
        results = predict(group, model)
        write(OUT / (group + "-selected.json"), results)
        print(group, results["scanned"], results["candidates"], len(results["chosen"]))


def selected(group):
    record = read(OUT / (group + "-selected.json"))
    if record["base"] != bindings(group)["source"] or record["model"] != digest(OUT / "model.json"):
        raise ValueError("Stale forecasts")
    return record["chosen"]


def audit(ref, start, poly, g):
    from shapely.geometry import Point

    # A vertex inside a previously over-wide mask is covered even if the
    # old boundary was far from it. Test containment, not exact corner fit.
    corners = [Point(pt) for pt in ref.exterior.coords[:-1] if start.distance(Point(pt)) <= 2.0]
    distances = [poly.distance(pt) * g for pt in corners]
    return dict(
        coveredBefore=len(corners),
        lost=sum(d > 2 * g for d in distances),
        toleranceM=2 * g,
        furthestM=max(distances, default=0.0),
        cutM2=ref.intersection(start).difference(poly).area * g * g,
        gainedM2=ref.difference(start).intersection(poly).area * g * g,
    )


def compare(uid, old, ref, p, g, change):
    before = old["after"]
    row = dict(
        id=old["id"],
        vertex=old["vertex"],
        before=before,
        after=before,
        evidence=None,
        outline=None,
        index=uid,
    )
    if not change:
        return row
    poly = Polygon(change["outline"])
    if not poly.is_valid:
        raise ValueError("Invalid outline")
    after = measure(ref, p, poly, g)
    verified = measure(*[set_precision(z, 0.0001 / g) for z in [ref, p, poly]], g)
    if any(verified[k] != after[k] for k in ("hit", "false")):
        raise ValueError("Unstable judgement")
    row.update(
        change,
        after=after,
        checked=verified,
        wholeRoof=whole_roof(before, after),
        corners=audit(ref, p, poly, g),
    )
    return row


def score():
    from .check_turn_jitter import variants

    model = digest(OUT / "model.json")
    prev = read(PREV / "predictions.json")
    changes = prev["changes"].copy()
    source = read(base.ASSOCIATION / "predictions.json")["rows"]
    for uid, proposal in selected("local").items():
        data = source[uid]
        if data["parts"] or uid in changes:
            raise ValueError("Protected roof")
        changes[uid] = dict(
            photo=data["source"],
            outline=(np.asarray(proposal["outline"]) - data["origin"]).tolist(),
            evidence=proposal["evidence"],
            review=True,
        )
    write(
        OUT / "predictions.json",
        dict(
            rows=prev["rows"], changes=changes, base=digest(PREV / "predictions.json"), model=model
        ),
    )
    base.score(OUT, PREV)
    changes = selected("controls")
    controls = read(PREV / "controls.json")["groups"]
    for uid, proposal in changes.items():
        split, case = uid.split("/", 1)
        controls[split]["changes"].append(dict(id=case, **proposal))
    write(OUT / "controls.json", dict(groups=controls, model=model))
    changes = selected("challenge")
    records = []
    for i, (x, parent, old) in enumerate(targets()):
        uid = str(i)
        if uid in changes and (
            parent["outline"] or old["outline"] or x["protected"] or x["previous"]
        ):
            raise ValueError("Earlier proposal changed")
        r = compare(
            uid, old, from_wkt(x["reference"]), from_wkt(x["start"]), x["g"], changes.get(uid)
        )
        # Mark the focus group only after the full blind predictions are saved.
        focus = old.get("diagnosis", {}).get("wholeRoof", {}).get("improved", False)
        r.update(kind=x["kind"], foliage=old["foliage"], focus=focus)
        records.append(r)
    total = groups(records)
    total["focus"] = totals([r for r in records if r["focus"]])
    write(
        OUT / "challenge.json",
        dict(model=model, earlier=digest(PREV / "challenge.json"), trials=records, totals=total),
    )
    print("steps", total["stairs"])
    print("six", total["focus"])
    shifted = []
    changes = selected("sensitivity")
    for j, (item, (uid, (p, _, g, ref))) in enumerate(
        zip(read(PREV / "sensitivity.json")["trials"], variants(), strict=True)
    ):
        if (item["id"], item["vertex"], item["direction"]) != uid:
            raise ValueError("Wrong perturbation")
        r = compare(str(j), item, ref, p, g, changes.get(str(j)))
        r["direction"] = uid[-1]
        if r["evidence"]:
            r["start"] = list(p.exterior.coords)
        shifted.append(r)
    print("perturbed", totals(shifted))
    write(
        OUT / "sensitivity.json",
        dict(
            model=model,
            earlier=digest(PREV / "sensitivity.json"),
            trials=shifted,
            totals=totals(shifted),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=[*streams, "predict", "score"])
    mode = parser.parse_args().action
    if mode == "predict":
        predict_all()
    elif mode == "score":
        score()
    else:
        prepare(mode)
