"""Replay the fixed human and survey answers after sealing the offline alternatives."""

from collections import Counter

from shapely import Polygon

from . import freeze_eave_shadow_join as run
from .collect_eave_shadow_join import OUT, WORK, archive, digest, old, parent, read, save
from .score_eave_routing import LIMIT, grade

prior = parent.gate.judge
REPORT = OUT / "comparison.json"
SCORES = WORK / "scores.json"


def perimeter():
    rows = []
    historical = read(prior.REPORT)["local"]
    for r, (_, answer, ref), saved in zip(
        read(run.LOCAL), archive.prior.score.local_targets(), historical, strict=True
    ):
        if r["code"] != saved["code"] or r["code"] != ref["code"]:
            raise ValueError("Local identity changed")
        out = prior.local(r, answer)
        if any(
            saved["values"]["after"][key] != out["values"]["before"][key]
            for key in ("maxM", "extra", "missing", "iou")
        ):
            raise ValueError("Local baseline drift")
        rows.append(dict(**out, group=ref["group"]))
    metrics = {
        k: prior.batch([r for r in rows if r["group"] == k]) for k in ("edited", "accepted")
    }
    metrics["flags"] = prior.batch(
        [r for r in rows if r["group"] == "edited" and r["frame"] == "shift"]
    )
    return metrics, rows


def stats(values):
    if not values:
        return {}
    result = {}
    for key in ("before", "geometry", "context", "after"):
        a = [x["values"][key] for x in values]
        result[key] = dict(
            n=len(a),
            misses=sum(m["maxM"] > LIMIT for m in a),
            iou=round(sum(m["iou"] for m in a) / len(a), 6),
            **{
                k: round(sum(m[k] for m in a), 3)
                for k in ("found", "wrong", "covered", "outside", "split")
            },
        )
    return result


def levels():
    history = read(prior.DETAIL)["scores"]
    original = read(old.LEVELS)
    fix = read(parent.REPORT)["changes"]
    detail = []
    unknown = []
    groups = {}
    for name, rows in read(run.SURVEY).items():
        archived = {r["code"]: r for r in history[name]}
        measured = []
        for r, prev, ref in zip(rows, original[name], prior.targets(name), strict=True):
            k = r["code"]
            x, y = ref["input"], ref["reference"]
            if not (k == prev["code"] == x["id"] and prev["sha"] == r["sha"] == y["photo"]):
                raise ValueError("Different inputs")
            if k not in archived:
                if y["policy"] in ("intact", "separate"):
                    raise ValueError("Lost eligibility")
                if r["veto"]:
                    unknown.append(k)
                continue
            before = archived[k]["values"]["after"].copy()
            if k in fix:
                before["maxM"] = fix[k]["now"]
            single = before
            if r["geometry"] or r["context"] or r["veto"]:
                if not before["split"]:
                    raise ValueError("Cannot merge")
                p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
                top, _ = archive.prior.score.fit.truth(ref)
                upper, _ = parent.emit(p, prev["after"])
                test = grade(p, upper, top, r["g"])
                if test["maxM"] != before["maxM"] or abs(test["iou"] - before["iou"]) > 1.1e-6:
                    raise ValueError("Inconsistent baseline")
                single = dict(
                    split=False,
                    found=False,
                    wrong=False,
                    covered=0.0,
                    outside=0.0,
                    **grade(p, p, top, r["g"]),
                )
            if r["veto"] != (r["after"].get("route") == "check shadow") or (
                not r["veto"] and r["after"] != prev["after"]
            ):
                raise ValueError("Incorrect routing")
            vals = dict(
                before=before,
                after=single if r["veto"] else before,
                geometry=single if r["geometry"] else before,
                context=single if r["context"] else before,
            )
            measured.append(
                dict(
                    code=k,
                    group=name,
                    dark=prev["dark"],
                    checked="evidence" in r,
                    policy=y["policy"],
                    changed=r["veto"],
                    values=vals,
                )
            )
        if len(measured) != len(archived):
            raise ValueError("Incomplete group")
        groups[name] = stats(measured)
        detail.extend(measured)
    for tag, subset in [
        ("pooled", detail),
        ("lowLight", [r for r in detail if r["dark"]]),
        ("checked", [r for r in detail if r["checked"]]),
        ("oldDark", [r for r in detail if r["dark"] and r["group"] in ("audit", "confirmation")]),
    ]:
        groups[tag] = stats(subset)
    return groups, detail, unknown


def stress():
    items = []
    last = None
    for r in read(run.STRESS):
        if r["kind"] == "intact":
            truth = Polygon(r["before"])
        elif last is not None and r["code"] == items[-1]["code"]:
            truth = last
        else:
            raise ValueError("Unpaired challenge")
        last = truth
        items.append(dict(**prior.local(r, truth), kind=r["kind"]))
    return {
        k: prior.batch([r for r in items if r["kind"] == k]) for k in ("simulated", "intact")
    } if items else {}, items


def evaluate():
    run.verify()
    if digest(prior.DETAIL) != read(prior.REPORT)["details"]:
        raise ValueError("Archived answer changed")
    if digest(run.INPUTS.parent / "local-labels.json") != read(archive.HOLD)["labels"]:
        raise ValueError("Human labels changed")
    metrics, rows = perimeter()
    groups, detail, unknown = levels()
    tested, challenge = stress()
    save(SCORES, dict(levels=detail, challenge=challenge))
    counts = Counter(r["route"] for b in read(run.SURVEY).values() for r in b)
    save(
        REPORT,
        dict(
            lock=digest(run.LOCK),
            detail=digest(SCORES),
            local=rows,
            metrics=metrics,
            levels=groups,
            unknown=unknown,
            routes=dict(counts),
            stress=tested,
            changed=[r for r in detail if r["changed"]],
        ),
    )
    print(digest(REPORT), counts)
    for k, result in metrics.items():
        print(k, result["after"])
    print(
        "changed",
        len(unknown),
        [(r["code"][:11], r["values"]["before"]["found"]) for r in detail if r["changed"]],
    )
    print("stress", len(challenge))


if __name__ == "__main__":
    evaluate()
