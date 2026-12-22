"""Measure frozen surface alternatives, including partial gains and new excess area."""

import csv
from itertools import chain
from pathlib import Path

from shapely import Polygon, from_wkt

from .freeze_cover_roles import GROUPS, MODES, NAME, check, data, source
from .reserve_contact_check import ROOT, digest, read, write
from .reserve_cover_roofs import CACHE, OUT
from .score_lower_sections import measure, summarise


def judge(g):
    options = read(OUT / (g + ".json"))
    old = read(source.CACHE / (g + "-scores.json")) if g != NAME else None
    candidates = iter(data.load(g))
    rows = []
    for job, items, near in data.frames(g):
        t = job[1]
        f = ROOT / (t + "-labels.json")
        if digest(f) != job[2][2]:
            raise ValueError("Target changed")
        for a, target in zip(items, read(f), strict=True):
            r = next(candidates)
            k = len(rows)
            d = options.get(str(k), {})
            uid = a["uid"]
            kind = target["kind"]
            if not (
                d.get("uid", uid) == target["uid"] == uid == r["uid"]
                and r["index"] == k
                and a["p"] == r["p"]
            ):
                raise ValueError("Different subject")
            p, truth = from_wkt(a["p"]), from_wkt(target["reference"])
            row = dict(
                group=g,
                tile=t,
                index=k,
                uid=uid,
                id=uid[3:11] + ("-C" if kind == "intact" else ""),
                kind=kind,
                withNeighbours=bool(near[uid]),
                candidate=bool(r["offers"]),
                deferred=r["action"],
            )
            for mode in MODES:
                proposal = d.get(mode)
                if proposal:
                    if r["auto"] or not proposal.get("review"):
                        raise ValueError("Replaced existing acceptance")
                    for part in proposal.get("parts", [proposal]):
                        patch = Polygon(part["part"])
                        if any(patch.distance(o) * 0.125 <= 1.25 for o in near[uid]):
                            raise ValueError("Too close to neighbour")
                row[mode] = measure(p, truth, r["auto"] or proposal, 0.125, near[uid])
                if row[mode]["neighbour"]:
                    raise ValueError("Mapped collision")
            if old and (old[k]["proposed"] != row["previous"] or old[k]["uid"] != uid):
                raise ValueError("Changed old results")
            row["before"] = row["previous"]
            row["dual"] = len((d.get("roles") or {}).get("parts", [])) > 1
            rows.append(row)
    assert next(candidates, None) is None
    write(CACHE / (g + "-scores.json"), rows)
    return rows


def main():
    check()
    all_rows = list(chain.from_iterable(judge(g) for g in GROUPS))
    local = read(source.first.OUT / "local.json")
    assert len(local["scores"]) == 190 and all(
        r["metrics"]["prior"] == r["metrics"]["new"] for r in local["scores"]
    )
    report = dict(
        local=local["stats"], sealed=digest(OUT / "locked.json"), judge=digest(Path(__file__))
    )
    for name, groups in [
        ("fresh", [NAME]),
        ("previous", ["veranda"]),
        ("regression", ["abut", "offset"]),
    ]:
        rows = [r for r in all_rows if r["group"] in groups]
        stat = {k: summarise(rows, k, MODES, False) for k in ("level", "intact")}
        stat["gained"] = sum(
            r["roles"]["recovered"] and not r["previous"]["recovered"] for r in rows
        )
        stat["lost"] = sum(r["previous"]["recovered"] and not r["roles"]["recovered"] for r in rows)
        stat["dual"] = sum(r["dual"] for r in rows)
        report[name] = stat
        print(
            name,
            stat["level"]["n"],
            stat["intact"]["n"],
            "gains/losses/dual",
            stat["gained"],
            stat["lost"],
            stat["dual"],
        )
        for key in MODES:
            a, b = stat["level"][key], stat["intact"][key]
            print(
                key,
                a["misses"],
                a["false"],
                b["false"],
                round(100 * a["iou"], 3),
                round(a["matchedM2"], 2),
                round(a["excessM2"], 2),
                round(b["excessM2"], 2),
            )
        for r in rows:
            if r["previous"] != r["roles"]:
                print(
                    r["id"],
                    r["index"],
                    *[round(r[k]["iou"] * 100, 2) for k in ("previous", "roles")],
                    r["dual"],
                )
    write(OUT / "report.json", report)
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        cols = ["group", "tile", "index", "uid", "kind", "deferred", "dual"]
        keys = list(all_rows[0]["previous"])
        writer.writerow(cols + [m + "_" + k for m in MODES for k in keys])
        writer.writerows(
            [[r[k] for k in cols] + [r[m][k] for m in MODES for k in keys] for r in all_rows]
        )


if __name__ == "__main__":
    main()
