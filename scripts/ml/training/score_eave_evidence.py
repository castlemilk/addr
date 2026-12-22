"""Judge locked real drawings and inject errors only into the isolated stress trials."""

from collections import Counter, defaultdict

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import freeze_eave_evidence as test

OUT, CACHE, read, save = test.OUT, test.CACHE, test.read, test.save
MODES = ("input", *test.MODES)


def measure(p, q, g):
    return dict(
        maxM=round(p.hausdorff_distance(q) * g, 4),
        iou=round(p.intersection(q).area / p.union(q).area, 6),
        missing=round(q.difference(p).area * g * g, 3),
        extra=round(p.difference(q).area * g * g, 3),
    )


def evaluate(row, target, kind, code):
    original = Polygon(row["p"])
    by_mode = {"input": dict(status="input", **measure(original, target, row["g"]))}
    for mode, out in row["actions"].items():
        p = Polygon(out["proposal"]) if out["proposal"] else original
        by_mode[mode] = dict(
            status=out["status"], reason=out["reason"], **measure(p, target, row["g"])
        )
    return dict(code=code, kind=kind, values=by_mode)


def distort(p, g):
    yield "clean", p
    xy = np.asarray(p.exterior.coords)[:-1]
    for i, (x, y) in enumerate([(1, 0), (0, 1), (-1, 0), (0, -1)]):
        yield "shift", translate(p, x * 1.5 / g, y * 1.5 / g)
        j = (i + 1) % 4
        side = xy[j] - xy[i]
        normal = side[::-1] * [1, -1] / np.linalg.norm(side)
        if not p.exterior.is_ccw:
            normal = -normal
        for k, sign in (("outward", 1), ("cut", -1)):
            pts = xy.copy()
            pts[[i, j]] += sign * normal / g
            yield k, Polygon(pts)


def summarize(cases):
    summaries = {}
    for mode in MODES:
        v = [r["values"][mode] for r in cases]
        start = [r["values"]["input"]["maxM"] for r in cases]
        errors = [r["maxM"] for r in v]
        summaries[mode] = dict(
            n=len(v),
            within=sum(e <= 0.35 for e in errors),
            flagged=sum(r["status"] not in ["input", "supported"] for r in v),
            moves=sum(r["status"] in ["offset", "edge_fit"] for r in v),
            whole=sum(r["status"] == "offset" for r in v),
            better=sum(a < b for a, b in zip(errors, start, strict=True)),
            worse=sum(a > b for a, b in zip(errors, start, strict=True)),
            **{
                k: round(float(np.mean([r[k] for r in v])), 5)
                for k in ("maxM", "iou", "missing", "extra")
            },
        )
    return summaries


def marks(name, source):
    path = OUT / (name + "-read.json")
    rows = read(path if path.exists() else CACHE / (name + "-read.json"))
    expected = {r["code"]: r["sha"] for r in source}
    if len(rows) != len(expected) or {r["code"]: r["sha"] for r in rows} != expected:
        raise ValueError("Unpaired blind read")
    for row in rows:
        if not row.get("note") or row["confidence"] not in ["high", "medium", "low"]:
            raise ValueError("Incomplete reader evidence")
    save(path, rows)
    return {r["code"]: r for r in rows}


def old_pixels(rows):
    jobs = {j[1]: j for j, _ in test.audit.sources()}
    for tile in sorted({r["tile"] for r in rows}):
        j = jobs[tile]
        _, origins, folder = test.cal.training.locate(j)
        h, _ = test.load_height(tile)
        for r in rows:
            if r["tile"] != tile:
                continue
            rgb = test.photo(folder / (r["uid"] + ".png"), r["sha"])
            z = test.wall.grid(rgb, test.audit.G, h, origins[r["uid"]] * test.audit.G, 0.5)
            yield r, rgb, z


def judge():
    test.verify()
    pack = test.weights()
    pred = read(OUT / "predictions.json")
    stress = read(OUT / "disputes.json")
    initial = read(test.PRIOR / "visual-checks.json")
    first = {}
    for r in pred["archive"]:
        if r["layer"] == "drawing":
            first.setdefault(r["uid"], r)
    new = {r["uid"]: r for r in pred["new"]}
    blind = marks("blind", new.values())
    extra = marks("stress", stress)
    cases = defaultdict(list)
    log = []
    for rows, refs, group in [
        (pred["new"], blind, "fresh"),
        (stress, extra, "disputes"),
        (initial, None, "replay"),
    ]:
        for s in rows:
            code = s["code"] if refs else s["uid"][3:11]
            info = refs[code] if refs else s
            row = (first if group != "fresh" else new)[s["uid"]]
            if row["sha"] != info["sha"]:
                raise ValueError("Wrong read")
            pts = info["points"]
            reviewed = (
                bool(pts)
                and len(pts) == 4
                and info["confidence"] != "low"
                and Polygon(pts).is_valid
            )
            log.append(dict(code=code, uid=s["uid"], group=group, used=reviewed))
            if reviewed:
                cases[group + "_source"].append(evaluate(row, Polygon(pts), "source", code))
    for a, p, rgb, z, near in test.fresh():
        row = new[a["uid"]]
        if test.run(p, rgb, row["g"], z, near, pack) != row["actions"]:
            raise ValueError("Prediction drift")
        info = blind[a["code"]]
        if not next(item["used"] for item in log if item["code"] == a["code"]):
            continue
        inject(cases, Polygon(info["points"]), a["code"], rgb, z, near, row["g"], pack, "fresh")
    for r, rgb, z in old_pixels(initial):
        if not r["points"]:
            continue
        # Earlier controlled challenge used only the photo and no exclusion mask.
        inject(
            cases, Polygon(r["points"]), r["uid"][3:11], rgb, z, [], test.audit.G, pack, "replay"
        )
    example = read(test.PRIOR / "example.json")
    special = next(
        r for r in pred["archive"] if r["uid"] == example["uid"] and r["layer"] == "main"
    )
    dd = evaluate(special, Polygon(example["trace"]), "main", "DD972CD7")
    archive = {}
    for layer in ("drawing", "main"):
        rows = [r for r in pred["archive"] if r["layer"] == layer]
        archive[layer] = {
            m: dict(Counter(r["actions"][m]["status"] for r in rows)) for m in test.MODES
        }
    groups = {name: summarize(data) for name, data in cases.items()}
    result = dict(
        prediction=test.digest(test.LOCK),
        marks={f: test.digest(OUT / (f + "-read.json")) for f in ["blind", "stress"]},
        groups=groups,
        dd=dd,
        archive=archive,
        log=log,
        cases=cases,
    )
    save(OUT / "report.json", result)
    for name, r in groups.items():
        print(
            name,
            r["input"]["n"],
            [
                (m, r[m]["moves"], r[m]["within"], r[m]["worse"], round(r[m]["maxM"], 3))
                for m in MODES
            ],
        )
    print("DD", dd["values"]["combined"])


def inject(cases, p, code, rgb, z, near, g, pack, group):
    for index, (kind, q) in enumerate(distort(p, g)):
        a = test.run(q, rgb, g, z, near, pack)
        case = evaluate(dict(p=q, g=g, actions=a), p, kind, code)
        case["index"] = index
        cases[group + "_" + kind].append(case)


if __name__ == "__main__":
    judge()
