"""Freeze geometry, baselines and diagnoses with a fixed scorer before adjudication."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import Polygon

from .. import roof_eave_ownership as model
from . import maps_eave_ownership as maps
from . import replicate_stepped_eaves as prior
from . import train_eave_ownership as fit
from .reserve_eave_ownership import (
    LOCAL,
    OUT,
    PARENT,
    SPLIT,
    STREET,
    WORK,
    bank,
    cities,
    digest,
    foreign,
    read,
    save,
)

PRED = WORK / "outputs.json"
LOCK = OUT / "lock.json"
CASES = OUT / "local.json"


def load_model():
    weights = read(OUT / "support.json")
    path = OUT / "support.npz"
    if (
        weights["features"] != fit.signature()
        or weights["sha"] != digest(path)
        or weights["trainer"] != digest(Path(fit.__file__))
    ):
        raise ValueError("Incompatible training")
    return dict(np.load(path))


def calibration(net):
    from scipy.special import expit

    x, y, k = fit.load("calibration")
    s = expit(fit.logits(x, net))
    take, evidence, strength = model.tests(x, s)
    ids = np.repeat(np.arange(len(k)), k[:, 2].astype(int))
    record = {}
    for name, rank, allow in [
        ("edges", strength, evidence),
        ("rank", s, s > 0.75),
        ("joint", s, take),
    ]:
        order = np.argsort(-rank, kind="stable")
        best = order[np.unique(ids[order], return_index=True)[1]]
        j = best[allow[best]]
        winners = j[y[j, 2] <= 0.01]
        record[name] = dict(
            raw=len(j),
            crossing=int((y[j, 2] > 0.01).sum()),
            selected=len(winners),
            wrong=int(((y[winners, 0] < 0.65) | (y[winners, 3] > 0.05)).sum()),
            damaged=int((k[ids[winners], 1] == "intact").sum()),
            corner=int((x[winners, -2] == 0).sum()),
            unique=len(set(k[ids[winners], 0])),
        )
    save(OUT / "calibration.json", record)
    print(record, flush=True)


def init():
    global net
    net = load_model()
    prior.run.init()


def forecast(uid, p, rgb, g, near, old, protect=False, pad=0, diagnostics=False):
    def ring(q):
        return (np.array(q.exterior.coords) - pad).tolist()

    accepted, detail, options = model.recover(p, rgb, g, near, net, protect)
    paths = {name: ring(q) for name, q in accepted.items()}
    tag = detail["reason"]
    if "joint" in accepted:
        paths["trial"] = paths["joint"]
    if old and old["accepted"]:
        q = Polygon(np.array(old["proposal"]) + pad)
        if prior.run.model.permit(p, q, g, near):
            paths["prior"] = ring(q)
        fixed, state = model.contact(p, q, g, near)
        if fixed is not None:
            paths["trial"] = ring(fixed)
            tag = "continued" if state == "nearby" else "prior"
        elif "trial" not in paths:
            tag = state
    overlap = 0.0
    if "trial" in paths:
        final = Polygon(np.array(paths["trial"]) + pad)
        addition = final.difference(p)
        overlap = max([addition.intersection(n).area * g * g for n in near] + [0.0])
        if overlap > 0.000001:
            raise ValueError(("Consumed peer", uid, overlap))
    result = dict(
        code=uid, actions=paths, trace=detail, reason=tag, peers=len(near), overlap=overlap
    )
    if diagnostics:
        result.update(
            before=ring(p),
            holes=[(np.asarray(v.coords) - pad).tolist() for v in p.interiors],
            g=g,
            options=[ring(v.shape) for v in options],
            pad=pad,
        )
    return result


def replays(context):
    prior_rows = {r["code"]: r for r in read(PARENT / "second.json")}
    records = []
    for uid, p, rgb, g, peers, protected, pad, sha in prior.run.local_inputs():
        earlier = prior_rows[uid]
        if earlier["image"] != sha:
            raise ValueError("Local source mismatch")
        row = forecast(uid, p, rgb, g, peers, earlier, protected, pad, True)
        row.update(sha=sha)
        records.append(row)
    controls = []
    for a in read(SPLIT)["street"]:
        file = STREET / (a["id"] + ".png")
        if digest(file) != a["chipSha256"]:
            raise ValueError("Original changed")
        if not a["rings"]:
            controls.append(dict(code=a["id"], reason="no outline", actions={}))
            continue
        rgb = np.asarray(bank.image(dict(image=dict(path=str(file), sha256=a["chipSha256"]))))
        p = Polygon(a["rings"][0], a["rings"][1:])
        # New local photos have no complete peer map. Only generate a shadow prediction for audit.
        controls.append(forecast(a["id"], p, rgb, a["g"], [], None, False, 0, True))
    historical = []
    for site in prior.run.TEST + ("repeat",):
        images = bank.roster(site)
        for k, r in prior_rows.items():
            if r.get("site") != site:
                continue
            inp = images[r["index"]][1]["input"]
            near = maps.shapes(context[inp["id"]])
            if inp["image"]["sha256"] != r["image"]:
                raise ValueError("Historical mismatch")
            historical.append(
                dict(
                    site=site,
                    index=r["index"],
                    kind=r["kind"],
                    before=r["before"],
                    g=r["g"],
                    **forecast(
                        k, Polygon(r["before"]), np.asarray(bank.image(inp)), r["g"], near, r
                    ),
                )
            )
    return records, controls, historical


def fresh():
    rows = foreign()
    if [[r["id"], r["tile"], r["image"]["sha256"]] for r in rows] != read(SPLIT)["cases"]:
        raise ValueError("City population")
    for r, y in zip(rows, cities.stream(LOCAL / "cities-labels.jsonl.gz"), strict=True):
        if (
            r["id"] != y["id"]
            or r["image"]["sha256"] != y["photo"]
            or y["usage"] != "evaluation-only"
        ):
            raise ValueError("Unbound survey")
        yield dict(input=r, reference=y)


def city(job):
    row, entries = job
    r = row["input"]
    uid = r["id"]
    if row["reference"]["policy"] not in ("intact", "separate"):
        return uid, "review only"
    scene = bank.survey(row)
    if scene is None:
        return uid, "ineligible geometry"
    p, _, rgb, g, seed = scene
    if len(p.exterior.coords) < 5:
        return uid, "too few sides"
    near = maps.shapes(entries)
    rows = []
    # Perturb only the outline. No actual changed pixels or survey target
    # enter forecast. Also replay the archived initial detector ring.
    native = Polygon(r["eave"]["ring"], r["eave"].get("holes", []))
    variants = [
        *fit.problems(p, g, seed),
        *((k, u) for k, u in fit.losses(p, g, seed) if k == "wing"),
    ]
    if native.is_valid and not native.is_empty and not native.interiors:
        variants.append(("archived", native))
    for kind, q in variants:
        code = uid + "-" + kind
        # Compare to the earlier wing-specific trial on the same intact
        # and wing populations. Other perturbations test this layer alone.
        old = None
        if kind in ("intact", "wing"):
            old = prior.second((code, q, rgb, g, [], False, 0, r["image"]["sha256"]))
        result = forecast(code, q, rgb, g, near, old)
        result.update(kind=kind, before=list(q.exterior.coords), g=g)
        rows.append(result)
    return uid, rows


def signature():
    files = [
        Path(__file__),
        Path(__file__).with_name("score_eave_ownership.py"),
        Path(model.__file__),
        Path(maps.__file__),
        Path(fit.__file__),
        Path(foreign.__code__.co_filename),
        Path(prior.__file__),
        Path(prior.run.old.__file__),
        Path(fit.losses.__code__.co_filename),
        Path(bank.__file__),
        Path(model.sample.__code__.co_filename),
        Path(fit.logits.__code__.co_filename),
        LOCAL / "local-labels.json",
        PARENT / "audit.json",
        PARENT / "second.json",
        PARENT / "second-locked.json",
        OUT / "map-inputs.json",
        OUT / "support.npz",
        OUT / "support.json",
        OUT / "packet.json",
        OUT / "calibration.json",
        SPLIT,
        CASES,
        PRED,
    ]
    return {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}


def main():
    if prior.signature() != read(prior.LOCK):
        raise ValueError("Changed parent")
    init()
    context = maps.peers()
    calibration(net)
    local, street, history = replays(context)
    save(CASES, dict(local=local, street=street))
    print(
        len(local),
        "local",
        len(street),
        "additional street",
        len(history),
        "survey replays",
        flush=True,
    )
    with ProcessPoolExecutor(5, initializer=init) as pool:
        results = {}
        jobs = ((v, context[v["input"]["id"]]) for v in fresh())
        for i, (uid, rows) in enumerate(pool.map(city, jobs, chunksize=7)):
            results[uid] = rows
            if i % 500 == 499:
                print(i + 1, flush=True)
    if len(results) != len(read(SPLIT)["cases"]):
        raise ValueError("Incomplete city forecast")
    save(PRED, dict(history=history, cities=results))
    save(LOCK, signature())
    print(digest(LOCK), flush=True)


if __name__ == "__main__":
    main()
