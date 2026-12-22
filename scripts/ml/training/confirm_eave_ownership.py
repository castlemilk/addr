"""Freeze a safety replay plus the independent 21-sheet evaluation. No label scoring here."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from .. import roof_eave_identity as guard
from . import eave_return_guides as guides
from . import freeze_eave_ownership as run
from . import holdout_eave_ownership as hold
from . import local_eave_routing as archive
from .reserve_eave_ownership import LOCAL, OUT, PARENT, PRIOR, WORK, bank, digest, read, save

FOLLOW = WORK / "confirmed.json"
LOCK = OUT / "confirmed-lock.json"
LOCAL_ROWS = OUT / "confirmed-local.json"


def restrict(row, guide=None, assembly=False):
    actions = {k: v for k, v in row["actions"].items() if k in ("trial", "prior")}
    reason = row["reason"]
    # Expose the unfiltered prediction separately from the prior layer.
    if "trial" in actions:
        actions["identity"] = actions["first"] = actions["trial"]
        if reason not in ("prior", "continued"):
            p = Polygon(row["before"], row.get("holes", []))
            keep, reason = guard.corroborate(
                p, Polygon(actions["trial"]), row["g"], row["trace"], guide, assembly
            )
            if not keep:
                del actions["trial"]
    return {**row, "reason": reason, "actions": actions}


def identity():
    first = guides.first_rows()
    local = {r["id"]: r for r in read(LOCAL / "local-inputs.json")}
    obs = {}
    originals = read(guides.OUT / "guides.json")
    for k, v in local.items():
        addr = first[k]["metadata"]["addr"]
        if addr["sceneId"] != v["scene"] or addr["base"]["imageSha256"] != v["sourceFrame"]:
            raise ValueError("Misregistered")
        obs[k] = guard.Observation(
            v["scene"], v["sourceFrame"], tuple(addr.get("objectIds") or ())
        )
        if guides.detector(v, first[k]) != originals[k]:
            raise ValueError("Guide changed")
    return obs, originals


def recheck():
    obs, originals = identity()
    frames = read(archive.parts.PREV / "predictions.json")["rows"]
    origins = {
        k: np.asarray(v["frame"]["bounds"][:2]) + v["frame"]["offset"] for k, v in frames.items()
    }
    inputs = {r["code"]: r for r in read(PRIOR / "predictions.json")["local"]}
    previous = {r["code"]: r for r in read(PARENT / "second.json")}
    trial = {r["code"]: r for r in read(run.CASES)["local"]}
    rows = []
    if not obs.keys() == inputs.keys() == origins.keys() == trial.keys():
        raise ValueError("Roster")
    for k, p, rgb, g, near, protect, pad, sha in run.prior.run.local_inputs():
        offset = np.asarray(inputs[k]["origin"])
        registered = []
        for other, origin in origins.items():
            delta = origin - origins[k]
            if other == k or np.max(np.abs(delta + offset)) >= 2 * max(
                3, rgb.shape[0] - 2 * pad, rgb.shape[1] - 2 * pad
            ):
                continue
            v = inputs[other]
            registered.append(
                (other, translate(Polygon(v["before"], v["holes"]), *(delta + pad)))
            )
        if len(registered) != len(near) or any(
            not a.equals_exact(b, 1e-5) for (_, a), b in zip(registered, near, strict=True)
        ):
            raise ValueError(("Wrong registration", k))
        keep, aliases = guard.occupancy(k, p, obs, registered)
        row = trial[k]
        if row["sha"] != sha:
            raise ValueError("Photo changed")
        if aliases:
            row = run.forecast(k, p, rgb, g, keep, previous[k], protect, pad, True)
            row.update(sha=sha)
        original = originals[k]
        guide = (
            translate(Polygon(original["ring"], original["holes"]), *offset) if original else None
        )
        safe = restrict(row, guide, len(obs[k].objects) != 1)
        safe.update(aliases=aliases)
        safe["actions"].pop("first", None)
        if "trial" in trial[k]["actions"]:
            safe["actions"]["first"] = trial[k]["actions"]["trial"]
        safe.pop("options", None)
        rows.append(safe)
    return rows


def candidates(job):
    row, peers = job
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
    context = run.maps.shapes(peers)
    native = Polygon(r["eave"]["ring"], r["eave"].get("holes", []))
    variants = list(run.fit.problems(p, g, seed))
    if native.is_valid and not native.is_empty and not native.interiors:
        variants.append(("archived", native))
    items = []
    for kind, q in variants:
        rec = run.forecast(uid + "-" + kind, q, rgb, g, context, None)
        rec.update(kind=kind, before=list(q.exterior.coords), g=g)
        items.append(restrict(rec))
    return uid, items


def signature():
    if run.signature() != read(run.LOCK) or run.prior.signature() != read(run.prior.LOCK):
        raise ValueError("First lock failed")
    files = [
        Path(__file__),
        Path(guard.__file__),
        Path(hold.__file__),
        Path(archive.__file__),
        Path(guides.__file__),
        guides.OUT / "guides.json",
        guides.vic.WORK / "mooroolbark-review-history.json",
        LOCAL / "local-inputs.json",
        Path(__file__).with_name("assess_eave_ownership.py"),
        hold.MANIFEST,
        hold.CONTEXT,
        run.LOCK,
        OUT / "report.json",
        FOLLOW,
        LOCAL_ROWS,
    ]
    return {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}


def main():
    if (
        run.signature() != read(run.LOCK)
        or digest(hold.CONTEXT) != read(hold.MANIFEST)["context"]
    ):
        raise ValueError("Bad forecast or context")
    run.init()
    local = recheck()
    save(LOCAL_ROWS, local)
    print(len(local), "rechecked", flush=True)
    prev = read(run.PRED)
    replay = [restrict(r) for r in prev["history"]]
    cities = {
        k: ([restrict(r) for r in rows] if isinstance(rows, list) else rows)
        for k, rows in prev["cities"].items()
    }
    context = read(hold.CONTEXT)
    jobs = ((r, context[r["input"]["id"]]) for r in hold.data())
    fresh = {}
    with ProcessPoolExecutor(5, initializer=run.init) as pool:
        for i, (uid, rows) in enumerate(pool.map(candidates, jobs, chunksize=8)):
            fresh[uid] = rows
            if i % 500 == 499:
                print(i + 1, flush=True)
    if set(fresh) != set(context):
        raise ValueError("Incomplete follow-up")
    save(FOLLOW, dict(history=replay, cities=cities, additional=fresh))
    save(LOCK, signature())
    print(digest(LOCK))


if __name__ == "__main__":
    main()
