"""Read labels after selection. Report proposal ranking independently from actual drawings."""

from collections import Counter
from pathlib import Path

from shapely import from_wkt
from shapely.geometry import Polygon

from . import replay_section_choice as replay
from .predict_shadow_eaves import write
from .replay_eave_continuity import last
from .score_lower_sections import measure, summarise
from .section_rank_data import OUT, PREV, TESTS, bank, digest, read, tables


def judge(g, frozen):
    prior = iter(replay.previous(g))
    picks = iter(frozen[g])
    src = read(bank.SOURCE / (g + ".json"))["items"] if g != "wide" else None
    for _, rs, _, y, others in tables(g, judge=True, context=True):
        i = 0
        for r in rs:
            uid, tile, before = next(prior)
            forecast = next(picks)
            assert uid == forecast["uid"] == r["uid"] and forecast["key"] == r["key"]
            n = r["count"]
            h = y[i : i + n]
            i += n
            ok = h.min(1) >= 0.65
            p = from_wkt(r["p"])
            truth = from_wkt((r if src is None else src[int(r["key"])])["reference"])
            assoc = others[uid]
            good = ok.any()
            keep = replay.select.clearance(r["q"], assoc, 0.125, 0.25) if good else None
            out = dict(
                group=g,
                tile=tile,
                key=r["key"],
                uid=uid,
                kind=r["kind"],
                candidate=bool(n),
                viable=bool(good),
                clear=bool(good and keep[ok].any()),
                withNeighbours=bool(assoc),
                deferred=forecast["decision"],
                before=measure(p, truth, before, 0.125, assoc),
                after=measure(p, truth, forecast["accepted"], 0.125, assoc),
            )
            for method in ("old", "top"):
                indices = forecast[method]
                out[method] = dict(
                    first=bool(indices and ok[indices[0]]),
                    three=bool(ok[indices].any()),
                    wrong=bool(indices and h[indices[0], 0] < 0.65),
                )
            if forecast["accepted"]:
                accepted = forecast["accepted"]
                added = (
                    Polygon(accepted["part"])
                    if "part" in accepted
                    else Polygon(accepted["outline"]).difference(p)
                )
                out["contact"] = any(added.distance(v) * 0.125 <= 0.25 - 1e-6 for v in assoc)
            yield out
        assert i == len(y)
    assert next(prior, None) is None and next(picks, None) is None


def summary(rows):
    data = {k: summarise(rows, k, methods=("before", "after")) for k in ("level", "intact")}
    todo = [
        r for r in rows if r["kind"] == "level" and r["viable"] and not r["before"]["recovered"]
    ]
    data.update(
        unpicked=dict(
            n=len(todo),
            clear=sum(r["clear"] for r in todo),
            now=sum(r["after"]["recovered"] for r in todo),
            **{
                k: {s: sum(r[k][s] for r in todo) for s in ("first", "three", "wrong")}
                for k in ("old", "top")
            },
        ),
        reasons=dict(Counter(r["deferred"] for r in rows)),
        lost=sum(r["before"]["recovered"] and not r["after"]["recovered"] for r in rows),
        contacts=sum(r.get("contact", False) for r in rows),
    )
    return data


def score(checked=True):
    path = OUT / ("checked.json" if checked else "frozen.json")
    pred = read(path)
    if checked:
        assert pred["scale"] == digest(OUT / "scale.json")
        assert read(OUT / "scale.json")["trial"] == digest(OUT / "frozen.json")
    policy = read(OUT / "model.json")
    if (
        pred["model"] != digest(OUT / "model.json")
        or policy["code"] != digest(Path(replay.__file__))
        or policy["choice"] != digest(Path(replay.select.__file__))
        or pred["local"] != digest(OUT / "predictions.json")
        or any(digest(PREV / file) != h for file, h in pred["prior"].items())
    ):
        raise ValueError("Stale predictions")
    last.base.score(OUT, PREV)
    prior = read(PREV / "local.json")
    new = read(OUT / "local.json")
    for k in ("227", "238"):
        a, b = [next(r for r in z["cases"] if r["code"] == k) for z in (prior, new)]
        assert (
            a["rings"]["new"] == b["rings"]["new"]
            and a["rings"]["reviewAfter"] == b["rings"]["reviewAfter"]
        )
    for name, groups in (("stress", TESTS), ("wide", ["wide"])):
        rows = [r for g in groups for r in judge(g, pred["groups"])]
        data = summary(rows)
        assert not any(data[k]["after"]["neighbour"] for k in ("level", "intact"))
        print(
            name,
            data["level"]["after"],
            data["intact"]["after"],
            data["unpicked"],
            data["contacts"],
            data["lost"],
        )
        write(
            OUT / (name + (".json" if checked else "-first.json")),
            dict(
                summary=data,
                rows=[
                    r
                    for r in rows
                    if r["kind"] == "level"
                    or r["before"]["changed"]
                    or r["after"]["changed"]
                    or r["deferred"] == "neighbour"
                ],
                model=pred["model"],
                forecast=digest(path),
                code=digest(Path(__file__)),
            ),
        )


if __name__ == "__main__":
    score(False)
    score()
