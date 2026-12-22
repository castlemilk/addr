"""Read the reserved surveys only after sealing every footprint. Shadow drafts are a separate audit."""

import csv
from collections import Counter

import numpy as np
from shapely import Polygon, from_wkt

from .freeze_wall_sections import (
    CACHE,
    DEST,
    EVAL,
    NAME,
    OUT,
    G,
    collected,
    digest,
    inputs,
    live,
    older,
    policy,
    prior,
    read,
    register,
    tables,
    wall,
    write,
)
from .judge_return_drawings import last, measure, summarise, targets


def assess(r, p, ref, neighbours, scores, a, rule):
    target = ref.difference(p)
    valid = []
    bank = r["bank"]
    local = live.context(p, bank, G, neighbours)
    for j, b in enumerate(bank):
        q = Polygon(b["ring"])
        if q.intersection(target).area >= 0.65 * max(q.area, target.area):
            valid.append(j)
    found = dict(matches=len(valid), sources=sorted({bank[j]["source"] for j in valid}))
    if not valid:
        return dict(**found, reason="no shape")
    best = max(valid, key=lambda j: scores[j])
    found.update(best=best, rank=1 + int(np.sum(scores > scores[best])))
    if local is None or all(
        wall.clearance(p, bank[j]["ring"], G, local) not in ("clear", "remote") for j in valid
    ):
        reason = "map proximity"
    elif not any(live.evidence(bank[j]["x"]) for j in valid):
        reason = "weak evidence"
    else:
        ranked = live.shortlist(p, bank, G, local, scores)
        if not ranked or ranked[0]["index"] not in valid:
            reason = "ranking"
        elif not live.physical(bank[ranked[0]["index"]]["x"]):
            reason = "edge evidence"
        else:
            opt = live.options(p, bank, G, neighbours, scores, a)
            if not opt:
                reason = "protected or shared"
            elif opt["score"] < rule["score"]:
                reason = "confidence"
            else:
                reason = "size or other"
    return dict(**found, reason=reason)


def inspect(g):
    stamps = read(OUT / "sealed.json")["results"][g]
    for suffix in ("changes", "shadows"):
        if stamps[suffix] != digest(OUT / (g + "-" + suffix + ".json")):
            raise ValueError("Reseal this run")
    changes = read(OUT / (g + "-changes.json"))
    drafts = read(OUT / (g + "-shadows.json"))
    old = prior(g)
    legacy = read(older.CACHE / (g + "-scores.json")) if g != NAME else None
    targets_iter = iter(targets(g))
    if g == older.NAME:
        earlier = read(older.OUT / "laser-audit.json")["examples"]
    weights = dict(np.load(OUT / "walls.npz"))
    rule = read(OUT / "dev.json")["rule"]
    i = 0
    for job, (t, items, _, _) in zip(tables(g), inputs(DEST / g), strict=True):
        diagnose = g in (NAME, older.NAME)
        data = collected(job) if diagnose else [None] * len(items)
        for r, obs in zip(items, data, strict=True):
            truth, near = next(targets_iter)
            uid = r["uid"]
            if uid != truth["uid"]:
                raise ValueError("Reordered answers")
            a = old[i]
            b = changes.get(str(i), a)
            p = from_wkt(r["p"])
            ref = from_wkt(truth["reference"])
            before, after = [measure(p, ref, d["pick"], G, near) for d in (a, b)]
            if legacy is not None and (legacy[i]["uid"] != uid or legacy[i]["after"] != before):
                raise ValueError(("Changed baseline", g, i))
            kind = truth["kind"]
            row = dict(
                id=uid[3:11] + ("-C" if kind == "intact" else ""),
                uid=uid,
                group=g,
                tile=t,
                index=i,
                kind=kind,
                candidate=bool(r["q"]),
                withNeighbours=bool(near),
                deferred=a["action"],
                before=before,
                after=after,
                changed=a is not b,
            )
            if a is not b:
                q = Polygon(b["pick"]["part"])
                if a["pick"] or min((q.distance(o) * G for o in near), default=999) <= 1.25:
                    raise ValueError("Changed accepted footprint or insufficient clearance")
                row.update(clearance=b["pick"]["clearance"], source=b["pick"]["source"])
            if diagnose and kind == "level":
                scores = live.score([d["x"] for d in obs["bank"]], weights) if obs["bank"] else []
                row["audit"] = assess(obs, p, ref, near, scores, a, rule)
                if after["recovered"]:
                    row["audit"]["reason"] = "drawn"
                if g == older.NAME:
                    e = earlier[i]
                    row["available"] = bool(e["original"] or e["rank"])
            if str(i) in drafts:
                z = drafts[str(i)]
                if not np.allclose(z["prior"], earlier[i]["topRing"]):
                    raise ValueError("Different laser winner")

                def metrics(q, p=p, ref=ref, near=near):
                    full = p.union(Polygon(q)).buffer(0)
                    if full.geom_type != "Polygon":
                        full = p.buffer(1e-9).union(Polygon(q)).buffer(-1e-9)
                    return measure(p, ref, dict(outline=list(full.exterior.coords)), G, near)

                row["shadow"] = dict(
                    before=metrics(z["prior"]), after=measure(p, ref, z["fit"], G, near)
                )
            yield row
            i += 1
    if next(targets_iter, None) or len(old) != i:
        raise ValueError("Missing rows")


def main():
    lock = read(OUT / "sealed.json")
    if (
        lock["policy"] != digest(OUT / "policy.json")
        or policy() != read(OUT / "policy.json")
        or lock["local"] != digest(OUT / "predictions.json")
    ):
        raise ValueError("Modified predictions")
    # Local scoring expects the identical lock under the common model filename.
    write(OUT / "model.json", read(OUT / "policy.json"))
    last.base.score(OUT, older.OUT)
    loc = read(OUT / "local.json")
    if len(loc["scores"]) != 190 or any(
        s["metrics"]["new"] != s["metrics"]["prior"] for s in loc["scores"]
    ):
        raise ValueError("Changed local fallback")
    all_rows = []
    with register():
        for g in EVAL:
            rows = list(inspect(g))
            write(CACHE / (g + "-scores.json"), rows)
            all_rows += rows
            for r in rows:
                if r["changed"]:
                    print(
                        g,
                        r["index"],
                        r["id"],
                        r["source"],
                        r["after"]["recovered"],
                        r["after"]["false"],
                        round(r["after"]["iou"], 4),
                    )
    results = dict(local=loc["stats"], sealed=digest(OUT / "sealed.json"))
    for g in (NAME, older.NAME, "historical"):
        rows = [
            r
            for r in all_rows
            if (r["group"] in ("trial", "confirm") if g == "historical" else r["group"] == g)
        ]
        results[g] = {
            kind: summarise(rows, kind, ("before", "after"), False) for kind in ("level", "intact")
        }
        if g != "historical":
            levels = [r for r in rows if r["kind"] == "level"]
            reasons = Counter(r["audit"]["reason"] for r in levels)
            results[g]["reasons"] = dict(reasons)
            print(g, reasons)
            if g == older.NAME:
                blocked = [r for r in levels if not r["available"]]
                results[g]["missingSearch"] = dict(
                    n=len(blocked),
                    found=sum(bool(r["audit"]["matches"]) for r in blocked),
                    sources=dict(Counter(s for r in blocked for s in r["audit"]["sources"])),
                )
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["set", "index", "id", "tile", "kind", "changed", "method", "clearance", "reason"]
            + [a + "_" + m for a in ("before", "after") for m in all_rows[0]["before"]]
        )
        for r in all_rows:
            writer.writerow(
                [
                    r["group"],
                    r["index"],
                    r["uid"],
                    r["tile"],
                    r["kind"],
                    r["changed"],
                    r.get("source"),
                    r.get("clearance"),
                    r.get("audit", {}).get("reason"),
                ]
                + list(r["before"].values())
                + list(r["after"].values())
            )
    results["shadows"] = [
        dict(id=r["id"], index=r["index"], kind=r["kind"], **r["shadow"])
        for r in all_rows
        if "shadow" in r
    ]
    write(OUT / "results.json", results)


if __name__ == "__main__":
    main()
