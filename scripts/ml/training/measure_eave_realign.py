"""Measure only frozen footprints and explicitly requested highest surfaces."""

from collections import Counter, defaultdict
from pathlib import Path

from shapely.geometry import shape

from . import judge_eave_realign as first
from . import surfaces_eave_realign as run
from .reserve_eave_realign import OUT, WORK, check, digest, read, save, source

DETAIL = WORK / "surface-scores.json"
REPORT = OUT / "surface-comparison.json"


def category(q, y, g):
    tol = 0.3501 / g
    return (
        ("both" if (y - q.buffer(tol, quad_segs=64)).area * g * g > 1e-6 else "excess")
        if (q - y.buffer(tol, quad_segs=64)).area * g * g > 1e-6
        else ("gap" if (y - q.buffer(tol, quad_segs=64)).area * g * g > 1e-6 else "within")
    )


def evaluate():
    check()
    if (
        run.signature() != read(run.LOCK)
        or digest(first.DETAIL) != read(first.REPORT)["files"][str(first.DETAIL)]
    ):
        raise ValueError("Unverified score join")
    original = read(first.DETAIL)
    index = {(r["code"], r["kind"]): (k, r) for k, group in original.items() for r in group}
    bygroup = defaultdict(list)
    start = read(first.run.PRED)
    for group, rows in read(run.PRED).items():
        for r, earlier in zip(rows, start[group], strict=True):
            k, prev = index.pop((r["code"], r["kind"]))
            if (
                any(r[t] != earlier[t] for t in ("image", "code", "g", "kind"))
                or r["shapes"]["before"] != earlier["shapes"]["before"]
            ):
                raise ValueError("Wrong score pair")
            y = source.poly(prev["truth"])
            s = first.grade.score(r, y, prev["number"])
            if s["values"]["before"] != prev["values"]["before"]:
                raise ValueError("Changed baseline")
            main = source.poly(r["shapes"]["main"])
            full = source.poly(r["shapes"]["before"])
            low = shape(r["lower"])
            if ((low | main) ^ full).area * r["g"] ** 2 > 1e-5 or (low & main).area * r[
                "g"
            ] ** 2 > 1e-5:
                raise ValueError("Partition mismatch")
            types = (
                {
                    n: category(source.poly(q), y, r["g"])
                    for n, q in r["shapes"].items()
                    if n in ("before", "after")
                }
                if group == "local"
                else {}
            )
            bygroup[k].append(
                dict(
                    s,
                    source=group,
                    categories=types,
                    lowerM2=low.area * r["g"] ** 2,
                    merit=r["merit"],
                )
            )
    if index:
        raise ValueError("Unscored inputs")
    return dict(bygroup)


def summary(rows):
    return dict(
        metrics={k: first.grade.metrics(batch) for k, batch in rows.items()},
        bySet={
            k: {
                name: first.grade.metrics(sub)
                for name in ["confirmation", "unseen"]
                if (sub := [v for v in batch if v["source"] == name])
            }
            for k, batch in rows.items()
        },
        local={
            k: {
                t: dict(Counter(v["categories"][t] for v in rows[k])) for t in ("before", "after")
            }
            for k in ("edited", "accepted")
        },
        changed={
            k: {
                t: [v["number"] for v in rows[k] if v["values"][t]["changed"]]
                for t in ("after", "suggestion", "main")
            }
            for k in ("edited", "accepted")
        },
        files={str(f): digest(f) for f in (Path(__file__), run.LOCK, first.REPORT, DETAIL)},
    )


if __name__ == "__main__":
    rows = evaluate()
    save(DETAIL, rows)
    out = summary(rows)
    save(REPORT, out)
    for k, metrics in out["metrics"].items():
        print(
            k,
            [
                (name, m["misses"], m["falseAdd"], m["falseCut"], m["iou"], m["wins"], m["worse"])
                for name, m in metrics.items()
            ],
        )
    print(out["local"])
