"""Build a local review page. Verify every photo and compare prior and new suggestions."""

import json
import os
from pathlib import Path

from shapely import Polygon, from_wkb

from .. import roof_eave_conflicts as conflicts
from . import confirm_eave_evidence as run

base, judge = run.base, run.judge
data, cache, read = run.FIRST, run.TEMP, run.read
chips = run.audit.frozen.data.CHIPS
# Priority affects the order of display only. The report and geometry are sealed.
FIRST = (
    "confirm-R19",
    "confirm-R16",
    "first-R17",
    "first-R14",
    "archive-DD972CD7",
    "archive-05F22041",
    "control-6B72A286",
    "confirm-R15",
    "confirm-R17",
    "stress-H03",
    "stress-H10",
    "stress-H13",
    "stress-H08",
    "stress-H14",
    "confirm-R09",
    "confirm-R21",
)


def controls(marks, report):
    selected = [m for m in marks if m["uid"][3:11] in ("05F22041", "42EA298D", "6B72A286")]
    pack = base.weights()
    for r, rgb, z in judge.old_pixels(selected):
        g = run.audit.G
        p = Polygon(r["points"])
        actions = run.route(p, rgb, g, [], base.run(p, rgb, g, z, [], pack))
        v = dict(group="control", uid=r["uid"], sha=r["sha"], p=r["points"], g=g, actions=actions)
        code = r["uid"][3:11]
        trial = next(t for t in report["cases"]["replay_clean"] if t["code"] == code)
        if judge.evaluate(v, p, "clean", code)["values"] != trial["values"]:
            raise ValueError("Control replay differs")
        yield v, r


def identity(v):
    return v["group"], v["uid"], v.get("layer", "source"), v.get("index", v.get("code"))


def check_records(rows):
    allocated = {
        s["uid"]: s
        for folder in [data, run.OUT]
        for s in read(folder / "allocation.json")["items"]
    }
    archived = iter(run.archive())
    checks = {}
    large = []
    for v in rows:
        if v["group"] in ("first", "confirm"):
            near = [from_wkb(w) for w in allocated[v["uid"]]["neighbours"]]
        else:
            prior, near = next(archived)
            if identity(prior) != identity(v) or any(prior[k] != v[k] for k in ("sha", "p")):
                raise ValueError("Mismatched archive")
        key = identity(v)
        if key in checks:
            raise ValueError("Repeated drawing")
        checks[key] = conflicts.inspect(v["p"], v["actions"]["review"]["proposal"], near, v["g"])
        p = Polygon(v["p"])
        if "tile" in v and checks[key]["before"] > p.area * v["g"] ** 2 * 0.5:
            records = read(run.ROOT / (v["tile"] + "-inputs.json"))["neighbours"][v["uid"]]
            large.append((v["uid"], p, [(u, from_wkb(w)) for u, w in records]))
    if next(archived, None) is not None:
        raise ValueError("Partial archive")
    related = conflicts.related(large)
    run.save(run.OUT / "related.json", dict(lock=run.digest(run.LOCK), related=related))
    run.save(
        run.OUT / "overlaps.json",
        dict(
            lock=run.digest(run.LOCK),
            checks=[
                dict(
                    group=k[0],
                    uid=k[1],
                    layer=k[2],
                    index=k[3],
                    **{field: value for field, value in info.items() if field != "rings"},
                )
                for k, info in checks.items()
            ],
        ),
    )
    for key, info in checks.items():
        info["linked"] = [u for u, targets in related.items() if key[1] in targets]
    return checks


def build():
    base.verify()
    report = read(run.OUT / "report.json")
    if run.sources() != read(run.LOCK) or run.digest(run.LOCK) != report["lock"]:
        raise ValueError("Unverified trial")
    rows = read(run.OUT / "predictions.json")
    overlaps = check_records(rows)
    cards = []
    displayed = set()

    def archived(uid, layer):
        # A single photograph can have multiple submitted drawings.
        (selected,) = (v for v in rows if v["uid"] == uid and v.get("layer") == layer)
        return selected

    def add(group, v, mark=None, site=""):
        displayed.add(identity(v))
        code = v["uid"][3:11]
        name = (mark or {}).get("code", code)
        key = group + "-" + name
        if group == "mapped":
            name = f"{v['layer']} {v['index']}"
            key = f"mapped-{code}-{v['layer']}-{v['index']}"
        source = chips / (v["uid"] + ".png")
        if group in ("first", "confirm", "stress"):
            folder = {
                "first": cache / "blind",
                "confirm": run.CACHE / "blind",
                "stress": cache / "stress",
            }[group]
            source = folder / (name + ".png")
        h, w, _ = base.photo(source, v["sha"]).shape
        if mark and mark["sha"] != v["sha"]:
            raise ValueError("Different review photo")
        scope = report["scopes"].get(("" if group == "stress" else group) + name, {})
        trace = (mark or {}).get("points", [])
        old, new = [v["actions"][k] for k in ("parent", "review")]
        rings = [v["p"], old["proposal"] or v["p"], new["proposal"] or v["p"]]
        metrics = []
        if trace and (mark or {}).get("confidence") != "low":
            target = Polygon(trace)
            metrics = [judge.measure(Polygon(q), target, v["g"]) for q in rings]
        conflict = overlaps.get(identity(v), {})
        if conflict.get("linked"):
            tag = "Shared map record"
        elif scope.get("scopeReview"):
            tag = "Check building records"
        elif conflict.get("status") in ("existing overlap", "new overlap"):
            tag = "Check mapped overlap"
        elif not metrics:
            tag = "Unresolved"
        elif metrics[2]["maxM"] > metrics[1]["maxM"]:
            tag = "Earlier fit closer"
        elif metrics[2]["maxM"] < metrics[1]["maxM"]:
            tag = "Trial closer"
        elif metrics[2]["maxM"] < metrics[0]["maxM"]:
            tag = "Correction retained"
        else:
            tag = "No change"
        cards.append(
            dict(
                key=key,
                code=code,
                name=name,
                group=group,
                site=site or v.get("tile", ""),
                tag=tag,
                src=os.path.relpath(source, data),
                w=w,
                h=h,
                rings=rings,
                metrics=metrics,
                scope=scope,
                conflict=conflict,
                trace=trace if metrics else [],
                confidence=(mark or {}).get("confidence", ""),
                reason=new["reason"],
                note=(mark or {}).get("note", ""),
                modes=[a["status"] for a in (old, new)],
            )
        )

    for group, folder in [("first", data), ("confirm", run.OUT)]:
        refs = {r["code"]: r for r in read(folder / "blind-read.json")}
        sites = {r["uid"]: r["site"] for r in read(folder / "allocation.json")["items"]}
        for v in rows:
            if v["group"] == group:
                add(group, v, refs[v["code"]], sites[v["uid"]])
    for r in read(data / "disputes.json"):
        ref = next(m for m in read(data / "stress-read.json") if m["code"] == r["code"])
        add("stress", archived(r["uid"], "drawing"), ref, r["site"])
    dd = read(base.PRIOR / "example.json")
    add(
        "archive",
        archived(dd["uid"], "main"),
        dict(
            sha=dd["sha"],
            points=dd["trace"],
            note="The main roof keeps its shift. The separate lower level still needs a check.",
        ),
    )
    marks = read(base.PRIOR / "visual-checks.json")
    for mark in marks:
        add("archive", archived(mark["uid"], "drawing"), mark)
    for v in rows:
        a = v["actions"]
        if (
            v.get("layer") == "drawing"
            and a["parent"]["status"] == "supported"
            and a["review"]["proposal"]
        ):
            add("check", v)
    for v, r in controls(marks, report):
        add("control", v, r, r["tile"])
    for v in sorted(rows, key=lambda v: -overlaps[identity(v)]["before"]):
        if identity(v) in displayed:
            continue
        item = overlaps[identity(v)]
        if item["status"] in ("existing overlap", "new overlap") or (
            v["actions"]["parent"]["proposal"] != v["actions"]["review"]["proposal"]
        ):
            add("mapped", v)
    cards.sort(key=lambda c: FIRST.index(c["key"]) if c["key"] in FIRST else len(FIRST))
    if len({c["key"] for c in cards}) != len(cards):
        raise ValueError("Duplicate photo key")
    template = Path(__file__).with_name("eave_compare.html").read_text()
    payload = json.dumps(cards, separators=(",", ":")).replace("<", r"\u003c")
    (data / "index.html").write_text(template.replace("/*CARDS*/", payload))
    print(len(cards), "verified views")


if __name__ == "__main__":
    build()
