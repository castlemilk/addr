"""Score final surfaces and full outlines against different answers after sealing all outputs."""

from collections import Counter

from shapely import Polygon

from . import freeze_eave_shade as run
from .reserve_eave_shade import LABEL, OUT, WORK, archive, digest, prev, read, save
from .score_eave_routing import LIMIT, grade, summary

DETAIL = WORK / "matched.json"
REPORT = OUT / "comparison.json"
assess = prev.trial.assess


def local(r, y):
    p = Polygon(r["before"], r["holes"])
    q = Polygon(r["after"], r["holes"])
    simple = Polygon(r["draft"]) if r.get("draft") else q
    g = r["g"]
    values = {}
    for name, u in dict(before=p, guide=simple, after=q).items():
        if not u.is_valid or u.is_empty or u.difference(p).area * g * g > 0.01:
            raise ValueError("Unsupported footprint change")
        loss = p.difference(u)
        cut = loss.area * g * g
        inside = loss.intersection(y).area * g * g
        values[name] = dict(
            **grade(p, u, y, g),
            cut=round(cut, 4),
            removed=round(inside, 4),
            falseCut=bool(cut > 0.01 and inside > 0.35 * cut),
        )
    return dict(
        code=r["code"], values=values, route=r["route"], frame=r["frame"], changed=not p.equals(q)
    )


def batch(rows):
    result = summary(rows)
    for name, s in result.items():
        v = [r["values"][name] for r in rows]
        s.update(
            falseCut=sum(m["falseCut"] for m in v),
            cut=round(sum(m["cut"] for m in v), 3),
            removed=round(sum(m["removed"] for m in v), 3),
        )
    values = [r["values"] for r in rows]
    return dict(
        **result,
        changes=sum(r["changed"] for r in rows),
        losses=sum(x["after"]["iou"] < x["before"]["iou"] for x in values),
        won=sum(x["before"]["maxM"] > LIMIT >= x["after"]["maxM"] for x in values),
        lost=sum(x["after"]["maxM"] > LIMIT >= x["before"]["maxM"] for x in values),
        residual=dict(
            Counter(
                (r["frame"] if r["frame"] != "local" else r["route"])
                for r in rows
                if r["values"]["after"]["maxM"] > LIMIT
            )
        ),
    )


def targets(k):
    if k != "additional":
        yield from prev.targets(k)
        return
    for x, y in zip(run.new(), prev.trial.history.cities.stream(LABEL), strict=True):
        if (
            x["id"] != y["id"]
            or y["photo"] != x["image"]["sha256"]
            or y["usage"] != "evaluation-only"
        ):
            raise ValueError("Wrong independent answer")
        yield dict(input=x, reference=y)


def upper(r, case):
    a = assess.one(r, case)
    b = assess.one({**r, "after": r["simple"]}, case)
    a["values"]["simple"] = b["values"]["after"]
    a.update(dark=r["dark"], offered=r["offered"], stage=r["stage"])
    return a


def levels(rows):
    d = assess.stats(rows)
    d["simple"] = assess.stats(
        [{**r, "values": {**r["values"], "after": r["values"]["simple"]}} for r in rows]
    )["after"]
    d["residual"] = dict(
        Counter(
            "split, other gap" if r["values"]["after"]["split"] else r["stage"]
            for r in rows
            if r["values"]["after"]["maxM"] > LIMIT
        )
    )
    return d


def evaluate():
    if not run.LOCK.is_file() or read(run.LOCK) != run.signature():
        raise ValueError("Unsealed experiment")
    original = read(prev.trial.score.REPORT)["local"]
    here = []
    for x, (_, y, ref), old in zip(
        read(run.LOCAL), archive.prior.score.local_targets(), original, strict=True
    ):
        if ref["code"] != x["code"] or x["code"] != old["code"]:
            raise ValueError("Case mismatch")
        r = local(x, y)
        if any(
            r["values"]["before"][key] != old["values"]["after"][key]
            for key in ["maxM", "iou", "extra", "missing"]
        ):
            raise ValueError("Baseline drift")
        here.append(dict(**r, group=ref["group"]))
    local_result = {
        k: batch([v for v in here if v["group"] == k]) for k in ["edited", "accepted"]
    }
    matches = {}
    stress = []
    counts = {}
    prior = read(prev.DETAIL)["levels"]
    for k, rows in read(run.LEVELS).items():
        measured = []
        track = {}
        for r, entry in zip(rows, targets(k), strict=True):
            if r["code"] != entry["input"]["id"]:
                raise ValueError("Unexpected case")
            if entry["reference"]["policy"] not in ("intact", "separate"):
                continue
            a = upper(r, entry)
            measured.append(a)
            if k == "additional":
                track[a["code"]] = entry
        if k != "additional":
            for r, last in zip(measured, prior[k], strict=True):
                if r["code"] != last["code"] or r["values"]["before"] != last["values"]["after"]:
                    raise ValueError("Level baseline drift")
        else:
            for r in read(run.RISK):
                if r["code"] not in track:
                    continue
                case = track[r["code"]]
                if case["reference"]["photo"] != r["sha"]:
                    raise ValueError("Wrong strip input")
                _, full = archive.prior.score.fit.truth(case)
                stress.append(dict(**local(r, full), kind=r["kind"]))
        matches[k] = measured
        counts[k] = dict(total=len(rows), eligible=len(measured))
    scores = {}
    for k, groups in dict(
        replay=archive.prior.SETS + archive.prior.REPLAY,
        other=tuple(archive.GROUPS),
        cities=("cities",),
        additional=("additional",),
    ).items():
        items = [r for group in groups for r in matches[group]]
        scores[k] = {
            n: levels([r for r in items if r["policy"] == n]) for n in ["intact", "separate"]
        }
        dark = [r for r in items if r["dark"]]
        if dark:
            scores[k]["dark"] = levels(dark)
    tests = {
        k: batch([r for r in stress if r["kind"] == k])
        for k in sorted(set(r["kind"] for r in stress))
    }
    return dict(
        lock=digest(run.LOCK),
        local=here,
        metrics=local_result,
        levels=scores,
        challenge=tests,
        counts=counts,
    ), dict(scores=matches, challenge=stress)


if __name__ == "__main__":
    result, rows = evaluate()
    save(DETAIL, rows)
    save(REPORT, dict(**result, details=digest(DETAIL)))
    print(result["metrics"]["edited"])
