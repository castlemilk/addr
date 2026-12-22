"""Lock predictions before opening labels. Compare single wall, supported extension and previous."""

import csv
import sys
from pathlib import Path

from shapely import Polygon, from_wkt

from .. import roof_eave_review as model
from . import check_cover_layers as old
from . import collect_eave_runs as data
from .reserve_contact_check import ROOT, digest, read, write
from .reserve_eave_runs import CACHE, NAME, OUT, SECOND, active
from .score_lower_sections import measure, summarise

NEW = (NAME, SECOND)
GROUPS = (*old.GROUPS, *NEW)
MODES = ("before", "broad", "eave")


def stamp():
    return dict(
        policy=digest(Path(model.__file__)),
        runner=digest(Path(__file__)),
        data=data.source(),
        weights=digest(OUT / "selector.npz"),
        meta=digest(OUT / "fit.json"),
        parent=digest(old.OUT / "locked.json"),
        previous={g: digest(old.CACHE / (g + "-options.json")) for g in GROUPS},
        inputs={g: [digest(data.path(j)) for j in data.jobs(g)] for g in GROUPS},
        results={g: digest(OUT / (g + ".json")) for g in GROUPS},
    )


def freeze():
    if (OUT / "locked.json").exists():
        raise ValueError("Frozen evaluation")
    old.check()
    spec = read(OUT / "fit.json")
    _, weights, threshold = model.load()
    seen = {k: set(spec[k]) for k in ("ids", "tiles", "photos")}
    policy = old.policy.rule()
    for g in GROUPS:
        with active(g):
            batch = old.data.load(g)
        keysets = dict(
            tiles={r["tile"] for r in batch},
            ids={r["uid"] for r in batch},
            photos={r["sha"] for r in batch},
        )
        for key, v in keysets.items():
            if seen[key] & v:
                raise ValueError(("Repeated input", g, key))
            seen[key].update(v)
        originals = read(old.OUT / (g + ".json")) if g not in NEW else {}
        i = 0
        plans = {}
        for job in data.jobs(g):
            x, ij = old.inputs.load(job)
            for pos, r in enumerate(data.load(job)):
                item = batch[i]
                k = str(i)
                i += 1
                if item["uid"] != r["uid"] or item["sha"] != r["sha"] or job[1] != item["tile"]:
                    raise ValueError(k)
                if item["auto"]:
                    continue
                p = from_wkt(item["p"])
                loc = ij[:, 0] == pos
                prev, separate = old.model.select(
                    p,
                    0.125,
                    item["baseline"],
                    item["offers"],
                    dict(zip(ij[loc, 1], x[loc], strict=True)),
                    policy,
                )
                if g not in NEW:
                    import json

                    if json.loads(json.dumps([prev, separate])) != [
                        originals.get(k, {}).get("layers"),
                        originals.get(k, {}).get("separate", []),
                    ]:
                        raise ValueError(("Prior proposal changed", k))
                c = model.classify(p, r["candidates"], data.G, weights)
                broad = None if prev else model.choose(c, threshold)
                draft = model.continuation(p, c, threshold, prev, separate)
                if prev or draft or broad or separate:
                    plans[k] = dict(
                        uid=r["uid"],
                        before=prev,
                        broad=broad or prev,
                        eave=draft or prev,
                        separate=separate,
                    )
        if i != len(batch):
            raise ValueError(g)
        write(OUT / (g + ".json"), plans)
        print(g, i, flush=True)
    write(OUT / "locked.json", stamp())


def verify():
    old.check()
    if read(OUT / "locked.json") != stamp():
        raise ValueError("Eave evaluation changed")


def judge(group):
    plans = read(OUT / (group + ".json"))
    with active(group):
        prior = old.data.load(group)
    existing = read(old.CACHE / (group + "-layers.json")) if group not in NEW else None
    rows = []
    for job in data.jobs(group):
        file = ROOT / (job[1] + "-labels.json")
        if digest(file) != job[2][2]:
            raise ValueError("Survey changed")
        items, near, _ = data.inputs(job)
        for a, r, y in zip(items, data.load(job), read(file), strict=True):
            i = len(rows)
            uid = a["uid"]
            plan = plans.get(str(i), {})
            b = prior[i]
            if not uid == b["uid"] == r["uid"] == y["uid"] == plan.get("uid", uid):
                raise ValueError(i)
            p = from_wkt(a["p"])
            t = from_wkt(y["reference"])
            v = dict(
                group=group,
                index=i,
                uid=uid,
                tile=job[1],
                kind=y["kind"],
                withNeighbours=bool(near[uid]),
                deferred=b["action"],
                candidate=bool(r["candidates"]),
            )
            for mode in MODES:
                pick = b["auto"] or plan.get(mode)
                if pick and pick.get("source") == "continuous eave":
                    if (
                        b["auto"]
                        or not pick["review"]
                        or pick["level"] != "unverified"
                        or any(
                            Polygon(pick["part"]).distance(other) * 0.125 <= 1.25
                            for other in near[uid]
                        )
                    ):
                        raise ValueError("Unsafe drawing")
                v[mode] = measure(p, t, pick, 0.125, near[uid])
                if v[mode]["neighbour"]:
                    raise ValueError("Collision")
            if existing and existing[i]["layers"] != v["before"]:
                raise ValueError("Replay changed")
            v["viable"] = bool(
                y["kind"] == "level"
                and any(measure(p, t, q, 0.125, [])["recovered"] for q in r["candidates"])
            )
            if v["before"] != v["eave"]:
                print(
                    group,
                    i,
                    uid[3:11],
                    plan["eave"]["support"],
                    *[round(v[key]["iou"] * 100, 3) for key in ["before", "eave"]],
                    flush=True,
                )
            rows.append(v)
    if len(rows) != len(prior):
        raise ValueError(group)
    write(CACHE / (group + "-scored.json"), rows)
    return rows


def score():
    verify()
    rows = [r for g in GROUPS for r in judge(g)]
    report = dict(locked=digest(OUT / "locked.json"), local=read(old.OUT / "report.json")["local"])
    for name, groups in [
        ("fresh", NEW),
        ("last", ("shelter",)),
        ("development", ("covers",)),
        ("older", ("veranda",)),
        ("archive", ("abut", "offset")),
    ]:
        sel = [r for r in rows if r["group"] in groups]
        report[name] = entry = {key: summarise(sel, key, MODES) for key in ("intact", "level")}
        entry["skipped"] = sum(r["viable"] and not r["eave"]["recovered"] for r in sel)
        print(name, entry["level"]["n"], entry["intact"]["n"], entry["skipped"])
        for mode in MODES:
            a = entry["level"][mode]
            print(
                mode,
                a["misses"],
                a["false"],
                entry["intact"][mode]["false"],
                round(100 * a["iou"], 4),
                round(a["matchedM2"], 2),
                round(a["excessM2"], 2),
            )
    write(OUT / "report.json", report)
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        cols = ["group", "index", "tile", "uid", "kind", "candidate", "viable"]
        names = [(mode, k) for mode in MODES for k in rows[0][mode]]
        writer.writerow(cols + [m + "_" + k for m, k in names])
        writer.writerows([[r[k] for k in cols] + [r[m][k] for m, k in names] for r in rows])


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise ValueError("Pass freeze or score")
