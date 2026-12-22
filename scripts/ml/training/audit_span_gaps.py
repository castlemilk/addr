"""Check the interruption detector on earlier attached shapes without rescanning for new ones."""

from collections import Counter

from shapely import from_wkt

from .. import roof_span_search as search
from .reserve_cover_spans import OUT, REPLAY, ROOT, data, digest, jobs, old, read, write


def inspect(group):
    prior = old.plan(group)
    start = 0
    counts = Counter()
    outcomes = []
    for j in jobs(group):
        items, near, folder = data.inputs(j)
        selected = [
            (k, a, prior[str(start + k)])
            for k, a in enumerate(items)
            if prior.get(str(start + k))
        ]
        start += len(items)
        if not selected:
            continue
        counts["additions"] += len(selected)
        if "path" not in j[-1]:
            continue
        h = data.raster(j[-1])
        raw = data.collected(j)
        path = ROOT / (j[1] + "-labels.json")
        if digest(path) != j[2][2]:
            raise ValueError("Different survey")
        refs = read(path)
        for k, a, before in selected:
            uid = a["uid"]
            if uid != refs[k]["uid"] or uid != raw[k]["uid"]:
                raise ValueError("Wrong case")
            if "origin" not in raw[k]:
                continue
            p = from_wkt(a["p"])
            kw = dict(surface=h, origin=raw[k]["origin"], neighbours=near[uid])
            z = search.grid(p, old.baseline.photo(a, folder), data.G, kw)
            profile = search.barrier(p, z, data.G, before)
            truth = from_wkt(refs[k]["reference"])
            s = old.parent.last.measure(p, truth, before, data.G, near[uid])
            counts["priorRecoveries"] += int(s["recovered"])
            counts["priorFalse"] += int(s["false"])
            if profile is None:
                continue
            counts["sampled"] += 1
            counts["sampledRecovered"] += int(s["recovered"])
            if search.gap(profile):
                counts["falseRemoved"] += int(s["false"])
                counts["lost"] += int(s["recovered"])
                counts["flags"] += 1
                outcomes.append(dict(group=group, uid=uid, profile=profile, before=s))
    return counts, outcomes


def inspect_all():
    counts = Counter()
    examples = []
    for g in old.GROUPS:
        if g == REPLAY:
            continue
        here, cases = inspect(g)
        counts.update(here)
        examples += cases
    return dict(counts=counts, changes=examples)


if __name__ == "__main__":
    result = inspect_all()
    print(result["counts"])
    for r in result["changes"]:
        print(r["group"], r["uid"][:11], r["before"]["false"], r["before"]["recovered"])
    write(OUT / "archive-gaps.json", result)
