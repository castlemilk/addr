"""Predict without reference geometry. Grade the locked selector and its new alternatives."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
from shapely.geometry import shape

from .. import roof_return_corners as model
from . import check_eave_choice as prior
from .backtest_shadow_eaves import stream, verify
from .check_eave_strips import footprint, grade
from .eave_return_samples import OUT, WORK, holdout
from .predict_shadow_eaves import digest, image, read, write
from .small_eave_returns import metric
from .train_eave_returns import bridge

GUIDES = "ce01e5001dacb18f396cdd9db08de2983dd88eab9d1586346c16ce7efd0c11f9"
ADJACENT = "a5a558a279d027d00117f018b5aad5bb17f1a9f84768c859c990b75569cc59b1"
LOCK = "0a0952a92ae94c3892eade46c423ba055a07dfb860863e6a625fa232ed441b57"


def neighbours(local):
    verify(OUT / "adjacent-sources.json", ADJACENT)
    spec = read(OUT / "adjacent-sources.json")
    verify(prior.OUT / "local.json", spec["source"])
    for k in ("inputs", "guides", "labels"):
        verify(OUT / f"adjacent-{k}.json", spec[k])
    inputs = read(OUT / "adjacent-inputs.json")
    frames = {r["sourceFrame"] for r in local}
    tiles = {(x, y) for r in local for x, y, _ in r["tiles"]}
    for r in inputs:
        seen = {(x, y) for x, y, _ in r["tiles"]}
        if r["sourceFrame"] in frames or seen & tiles:
            raise ValueError("Repeated neighbouring frame or map tile")
        frames.add(r["sourceFrame"])
        tiles.update(seen)
    return inputs


def sources():
    verify(prior.OUT / "lock.json", prior.LOCK)
    ref = read(prior.OUT / "lock.json")
    cached = {**read(prior.WORK / "archive.json"), **read(prior.WORK / "test.json")}
    prior.archive.check_predictions(prior.archive.decisions(cached), ref["decisions"])
    old = {**prior.archive.checked_inputs(), **prior.test_inputs()}
    rows = {"blind": holdout(), **old}
    verify(OUT / "guides.json", GUIDES)
    guides = read(OUT / "guides.json")
    if guides.keys() != {r["id"] for r in rows["local"]}:
        raise ValueError("Wrong local guide set")
    rows["adjacent"] = neighbours(rows["local"])
    extra = read(OUT / "adjacent-guides.json")
    if extra.keys() != {r["id"] for r in rows["adjacent"]} or extra.keys() & guides.keys():
        raise ValueError("Wrong adjacent guide set")
    guides.update(extra)
    for row in rows["local"] + rows["adjacent"]:
        g = guides[row["id"]]
        if g and (
            g["photo"] != row["image"]["sha256"]
            or g["frame"] != row["sourceFrame"]
            or g["revision"] != 1
        ):
            raise ValueError("Unbound pre-review trace")
    return rows, cached, guides


def predict(job):
    cv2.setNumThreads(1)
    row, before, guide, stress = job
    if before is None:
        before = prior.predict(row)[-1]
    seed = footprint(row["eave"])
    im = image(row)
    g = row["metresPerPixel"]
    parent = footprint(guide) if guide else None
    # Preserve every existing accepted split. Only reconsider actual skips.
    record = dict(before=before, after=before)
    if not before["proposal"] and not before.get("baseline"):
        if parent is not None:
            trial = model.inspect(im, seed, g, parent)
            if trial["proposal"]:
                record["after"] = trial
        # Keep the rejected, uncorroborated experiment separate.
        photo = model.inspect(im, seed, g)
        if photo["proposal"]:
            record["photoOnly"] = photo
    if stress:
        filled = bridge(seed, g)
        if filled is not None:
            choice = model.inspect(im, filled, g)
            record["stress"] = dict(input=model.polygon(filled), result=choice)
    return record


def run(groups, cache, guides):
    out = {}
    with ProcessPoolExecutor(4) as pool:
        for name, batch in groups.items():
            jobs = [
                (
                    r,
                    cache[name][r["id"]][-1] if name in cache else None,
                    guides.get(r["id"]) if name in ("local", "adjacent") else None,
                    name in ("blind", "test", "cities"),
                )
                for r in batch
            ]
            output = {
                r["id"]: result
                for r, result in zip(batch, pool.map(predict, jobs, chunksize=16), strict=True)
            }
            out[name] = output
            print(
                name,
                len(output),
                sum(q["before"] != q["after"] for q in output.values()),
                flush=True,
            )
    write(WORK / "drawings.json", out)
    return out


def labels(name):
    if name == "local":
        data = read(prior.OUT / "local-labels.json")
    elif name == "adjacent":
        data = read(OUT / "adjacent-labels.json")
    elif name == "blind":
        data = stream(OUT / "labels.jsonl.gz")
    elif name in ("test", "cities"):
        data = stream(prior.OUT / (("fresh" if name == "test" else name) + "-labels.jsonl.gz"))
    else:
        return prior.archive.references(name)
    return {z["id"]: z for z in data}


def comparison(r, z, one, two, local=False):
    scoring = prior.local_grade if local else grade
    a, b = [scoring(r, z, x) for x in (one, two)]
    changed = one != two
    result = dict(before=a, after=b, changed=changed)
    if (changed or local) and b["role"] != "review":
        ref = footprint(z) if local else shape(z["levels"][0]["outline"])

        def geom(q):
            return footprint(
                q["proposal"]["upper"] if q["proposal"] else q.get("baseline", r["eave"])
            )

        result["corners"] = [metric(ref, geom(p), r["metresPerPixel"]) for p in (one, two)]
        if local:
            result["residual"] = [
                prior.needs_inward_edit(geom(p), ref, r["metresPerPixel"]) for p in (one, two)
            ]
    return result


def judge(groups, out):
    scored = {}
    rejected = {}
    stress = {}
    if groups.keys() != out.keys():
        raise ValueError("Wrong datasets")
    for name, rows in groups.items():
        answers = labels(name)
        if not out[name].keys() == answers.keys() == {r["id"] for r in rows} or len(rows) != len(
            answers
        ):
            raise ValueError("Unmatched cases")
        table = scored[name] = {}
        rejected[name] = {}
        for r in rows:
            uid = r["id"]
            x, z = out[name][uid], answers[uid]
            local = name in ("local", "adjacent")
            table[uid] = comparison(r, z, x["before"], x["after"], local)
            if "photoOnly" in x or table[uid]["changed"]:
                rejected[name][uid] = comparison(
                    r, z, x["before"], x.get("photoOnly", x["before"]), local
                )
            else:
                rejected[name][uid] = table[uid]
            if "stress" in x:
                # The target for this controlled experiment is the original
                # combined eave. It is never used as a detector guide.
                alt = x["stress"]
                row = dict(r, eave=alt["input"])
                target = dict(
                    r["eave"], id=uid, photo=r["image"]["sha256"], group=name, status="simulated"
                )
                old = dict(reason="straightened", candidates=0, proposal=None)
                stress[uid] = comparison(row, target, old, alt["result"], True)
    return scored, rejected, stress


def summarize(table):
    result = {}
    for state in ("before", "after"):
        result[state] = prior.archive.summary([x[state] for x in table.values()])
    result["changes"] = sum(q["changed"] for q in table.values())
    if table and all("residual" in q for q in table.values()):
        result["residual"] = [sum(q["residual"][i] for q in table.values()) for i in (0, 1)]
        result["excessM2"] = [
            round(sum(q[k]["after"]["excess"] for q in table.values()), 3)
            for k in ("before", "after")
        ]
    turns = [q["corners"] for q in table.values() if "corners" in q]
    if turns:
        result["cornerCases"] = len(turns)
        result["corners"] = [
            {
                key: sum(int(b[i][key]) for b in turns)
                for key in ("marked", "misses", "extras", "hits")
            }
            for i in (0, 1)
        ]
    return result


def summaries(table):
    local = table["local"]
    pools = {
        "edited": {k: v for k, v in local.items() if v["before"]["group"] == "edited"},
        "confirmed": {k: v for k, v in local.items() if v["before"]["group"] == "accepted"},
        "blind": table["blind"],
        "adjacent": table["adjacent"],
        "previous": {**table["test"], **table["cities"]},
        "archive": {
            uid: q
            for name, rows in table.items()
            if name not in ("local", "blind", "test", "cities", "adjacent")
            for uid, q in rows.items()
        },
    }
    return {k: summarize(v) for k, v in pools.items()}


def signature(row):
    # Lock all proposed vertices and decisions but allow score roundoff.
    def clean(d):
        if not isinstance(d, dict):
            return d
        return {k: clean(v) for k, v in d.items() if k not in ("score", "scores")}

    return hashlib.sha256(
        json.dumps(clean(row), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def report(groups, outputs):
    tab, rejected, stress = judge(groups, outputs)
    results = summaries(tab)
    photo = summaries(rejected)
    challenge = dict(
        all=summarize(stress),
        fresh=summarize({uid: q for uid, q in stress.items() if uid in tab["blind"]}),
    )
    for k, v in results.items():
        print(
            k,
            v["changes"],
            v["before"]["graded"],
            v["after"]["graded"],
            "photo alone",
            photo[k]["after"]["graded"],
            flush=True,
        )
    write(WORK / "report.json", dict(summary=results, tables=tab, photoOnly=photo, stress=stress))
    decisions = {
        name: {uid: signature(row) for uid, row in rows.items()} for name, rows in outputs.items()
    }
    return dict(
        card=digest(model.MODEL.with_suffix(".json")),
        summary=results,
        photoOnly=photo,
        challenge=challenge,
        decisions=decisions,
    )


def verify_replay(result, lock, *, require_clean=False):
    prior.archive.check_predictions(result["decisions"], lock["decisions"])
    if result != lock:
        raise ValueError("Changed corner results")
    if require_clean and any(
        t["after"]["graded"]["falseCuts"] or t["after"]["unresolved"]
        for t in result["summary"].values()
    ):
        raise SystemExit("Review required before automatic changes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args()
    verify(OUT / "lock.json", LOCK)
    lock = read(OUT / "lock.json")
    verify(model.MODEL.with_suffix(".json"), lock["card"])
    groups, cached, guides = sources()
    result = report(groups, run(groups, cached, guides))
    verify_replay(result, lock, require_clean=args.require_clean)


if __name__ == "__main__":
    main()
