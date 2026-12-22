"""Score the projected perimeter independently of any height or internal split."""

from shapely import Polygon

from . import freeze_eave_height as run
from .reserve_eave_height import GROUPS, OUT, WORK, digest, gate, prior, read, save
from .score_eave_routing import grade

REPORT = OUT / "report.json"
DETAIL = WORK / "strips-scored.json"


def measure(row, y):
    p = Polygon(row["before"], row["holes"])
    q = Polygon(row["full"]) if row.get("full") else p
    estimate = row["route"] == "bounded run"
    long = row.get("detail", {}).get("long")
    g = row["g"]
    if not p.is_valid or not q.is_valid or q.is_empty or p.difference(q).area * g * g > 0.01:
        raise ValueError("Invalid outline")
    vs = dict(before=grade(p, p, y, g), after=grade(p, q, y, g))
    vs["supported"] = vs["before"] if estimate else vs["after"]
    vs["long"] = grade(p, Polygon(long), y, g) if long else vs["after"]
    if "naive" in row:
        vs["naive"] = grade(p, Polygon(row["naive"]), y, g)
    return dict(
        code=row["code"],
        decision=row["route"],
        frame=row.get("frame"),
        changed="full" in row,
        values=vs,
        overlap=0.0,
        outside=round(q.difference(p).difference(y).area * g * g, 4),
        recovered=round(q.difference(p).intersection(y).area * g * g, 4),
    )


def local():
    refs = list(prior.score.local_targets())
    parent = read(gate.judge.REPORT)["local"]
    for r, (_, y, ref), prev in zip(read(run.LOCAL), refs, parent, strict=True):
        result = measure(r, y)
        if (
            ref["code"] != r["code"]
            or prev["code"] != r["code"]
            or any(
                result["values"]["before"][k] != prev["values"]["after"][k]
                for k in ("iou", "maxM", "missing", "extra")
            )
        ):
            raise ValueError("Changed starting geometry or reference")
        result["group"] = ref["group"]
        yield result


def evaluate():
    if run.signature() != read(run.LOCK):
        raise ValueError("Changed predictions or scoring")
    rows = list(local())
    summary = {
        k: prior.score.groups([r for r in rows if r["group"] == k])
        for k in ("edited", "accepted")
    }
    tests = []
    for name, items in read(run.CASES).items():
        by_id = {r["input"]["id"]: r for r in GROUPS[name].data()}
        for item in items:
            ref = by_id[item["code"]]
            if item["sha"] != ref["reference"]["photo"]:
                raise ValueError("Changed strip case")
            if ref["reference"]["policy"] not in ("intact", "separate"):
                continue
            _, full = prior.score.fit.truth(ref)
            tests.append(dict(**measure(item, full), kind=item["kind"]))
    challenge = {
        k: prior.score.groups([r for r in tests if r["kind"] == k]) for k in ("clean", "short")
    }
    return dict(lock=digest(run.LOCK), metrics=summary, local=rows, challenge=challenge), tests


def main():
    result, details = evaluate()
    save(DETAIL, details)
    save(REPORT, dict(**result, details=digest(DETAIL)))
    print(result["metrics"]["edited"])


if __name__ == "__main__":
    main()
