"""Blind replay with the other real flight first on every registered pair in the three fresh towns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import eave_valley_paths, shadow_valleys, valley_capture_choice
from ..query_small_eaves import LIGHT_REVIEW_VERSION, missing_paths
from . import drainage_roof_samples as aerial
from . import shadow_valley_bench as bench
from .score_shadow_valleys import choices, label_choices, pack, supervised, total
from .small_eave_returns import digest, read, write

NEW_TOWNS = ("baden", "uster", "basel")


def roof_inputs(town, row):
    cv2.setNumThreads(1)
    root = bench.WORK / town
    uid, g = row["id"], row["g"]
    image, views = bench.photographs(root, row)
    other = views[0]
    file = root / "graphs" / (uid + ".json")
    if not file.is_file() and (town in NEW_TOWNS or town.removesuffix("-extra") in NEW_TOWNS):
        aerial.draw((root, row, False))
    bound = read(file)
    poly = bench.eave(bound)
    source = root / "scores" / (uid + ".json")
    raw = (
        read(source)
        if source.exists()
        else bench.seams.score(
            *bench.seams.features(image, poly, 2 * g, bound["graph"], views=views, factor=2)
        )
    )
    graph = bench.runs.resolve(
        bound["graph"], poly, 2 * g, raw, bench.seams.registered()[1]["policy"]
    )
    return image, other, poly, graph


def photograph(job):
    town, row = job
    image, other, poly, graph = roof_inputs(town, row)
    return row["id"], evaluate(town, row, other, image, poly, graph)


def evaluate(town, row, first, second, poly, graph):
    g = row["g"]
    result = dict(
        town=town, g=g, base=bench.drawn(graph), pair=row["pair"]["sha256"], primary=row["photo"]
    )
    with bench.bounded_solver():
        for version in ("v2", "shadow"):
            out = missing_paths(
                first,
                poly,
                2 * g,
                graph,
                [second],
                2,
                (0, 0),
                ranked=True,
                include_pool=True,
                shadow=version == "shadow",
            )
            assert out["missingPathModel"] == (
                bench.parent.VERSION if version == "v2" else shadow_valleys.VERSION
            )
            if version == "shadow":
                result["lighting"] = out["lightingReview"]
            result[version] = dict(
                live=[
                    {"points": q["points"], "onShadowEdge": 0} for q in out["missingValleyPaths"]
                ],
                fixed=[],
            )
            pool = out["missingPathPool"]
            result[version]["best"] = max(pool, key=lambda p: p["score"]) if pool else None
    return result


def both_flights(job):
    town, row = job
    image, other, poly, graph = roof_inputs(town, row)
    return row["id"], {
        mode: evaluate(town, row, a, b, poly, graph)
        for mode, a, b in [("newer", image, other), ("older", other, image)]
    }


def add_guard(rows, towns):
    threshold = read(shadow_valleys.CARD)["reviewThreshold"]
    for r in rows.values():
        old, new = r["v2"]["best"], r["shadow"]["best"]
        use = r["lighting"]["usedAlternate"] and valley_capture_choice.prefer_other(
            old and old["score"], new and new["score"], threshold
        )
        source = r["shadow" if use else "v2"]
        r["guarded"] = {**source, "fixed": [], "live": source["live"][:1]}
    budgets(rows, towns, ("v2", "shadow", "guarded"))


def budgets(results, towns, versions):
    for town in towns:
        roofs = [u for u, r in results.items() if r["town"] == town]
        for version in versions:
            picks = sorted(
                (
                    (results[u][version]["best"]["score"], u)
                    for u in roofs
                    if results[u][version]["best"]
                ),
                reverse=True,
            )
            for u in roofs:
                results[u][version]["fixed"] = []
            for _, u in picks[: round(0.05 * len(roofs))]:
                results[u][version]["fixed"] = [
                    dict(points=results[u][version]["best"]["points"], onShadowEdge=0)
                ]


def freeze():
    jobs = [(s, r) for s in bench.FRESH for r in bench.inputs(s) if r["pair"]["accepted"]]
    assert len(jobs) == 87
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(photograph, jobs))
    budgets(results, bench.FRESH, ("v2", "shadow"))
    file = bench.OUT / "other-flight-drawings.json"
    write(file, results)
    write(
        bench.OUT / "other-flight-seal.json",
        dict(
            drawings=digest(file),
            model=digest(shadow_valleys.CARD),
            parent=digest(bench.parent.CARD),
            firstStage=digest(eave_valley_paths.WEIGHTS),
            protocol="Follow-up on all 87 registered pairs from the 233-roof evaluation. Both reviewers start from the other actual flight, with the original available as their second observation. Keep the registered geometry, model cutoffs and town-level five-percent review budgets.",
        ),
    )


def grade():
    file = bench.OUT / "other-flight-drawings.json"
    seal = read(bench.OUT / "other-flight-seal.json")
    assert digest(file) == seal["drawings"] and digest(shadow_valleys.CARD) == seal["model"]
    results = read(file)
    add_guard(results, bench.FRESH)
    write(bench.OUT / "other-flight.json", comparisons(results, bench.FRESH))


def comparisons(results, towns):
    truth = {s: bench.refs(s) for s in towns}
    rows = []
    cache = {}
    versions = ("v2", "shadow", "guarded")
    for u, d in results.items():
        r = dict(id=u, swap=d["lighting"]["usedAlternate"], town=d["town"])
        for version in versions:
            r[version] = {
                k: supervised(u, d, truth[d["town"]][u]["valleys"], d[version][k], cache)
                for k in ("fixed", "live")
            }
        rows.append(r)

    def group(pool):
        return dict(
            roofs=len(pool),
            **{v: {k: total([r[v][k] for r in pool]) for k in ("fixed", "live")} for v in versions},
        )

    return dict(
        all=group(rows),
        changedCapture=group([r for r in rows if r["swap"]]),
        towns={s: group([r for r in rows if r["town"] == s]) for s in towns},
        perRoof=rows,
    )


def confirmation():
    roster = {s: bench.inputs(s) for s in NEW_TOWNS}
    old = [
        r
        for s in (
            *bench.FIT,
            "calibrate",
            *bench.FRESH,
            *bench.REPLAY,
            "burgdorf",
            "spiez",
            "fribourg",
            "winterthur",
        )
        for r in bench.inputs(s)
    ]
    known = {k: {r[k] for r in old} for k in ("id", "photo", "tile")}
    for rows in roster.values():
        for key in known:
            values = {r[key] for r in rows}
            assert not known[key].intersection(values)
            known[key].update(values)
    jobs = [(s, r) for s, rows in roster.items() for r in rows if r["pair"]["accepted"]]
    with ProcessPoolExecutor(max_workers=5) as pool:
        data = dict(pool.map(both_flights, jobs))
    draws = {m: {u: r[m] for u, r in data.items()} for m in ("newer", "older")}
    for rows in draws.values():
        add_guard(rows, NEW_TOWNS)
    f = bench.OUT / "real-flight-drawings.json"
    write(f, draws)
    write(
        bench.OUT / "real-flight-seal.json",
        dict(
            drawings=digest(f),
            protocol=digest(bench.OUT / "real-flight-protocol.json"),
            inputs=digest(bench.OUT / "real-flight-sources.json"),
            model=digest(shadow_valleys.CARD),
            choiceEngine=digest(Path(valley_capture_choice.__file__)),
            enrolled={s: len(v) for s, v in roster.items()},
            paired={s: sum(r["pair"]["accepted"] for r in a) for s, a in roster.items()},
        ),
    )


def mark_confirmation():
    file = bench.OUT / "real-flight-drawings.json"
    seal = read(bench.OUT / "real-flight-seal.json")
    assert (
        digest(file) == seal["drawings"]
        and digest(bench.OUT / "real-flight-protocol.json") == seal["protocol"]
    )
    assert digest(Path(valley_capture_choice.__file__)) == seal["choiceEngine"]
    flights = read(file)
    for rows in flights.values():
        for roof in rows.values():
            roof["guarded"]["live"] = roof["guarded"]["live"][:1]
    write(
        bench.OUT / "real-flight-comparison.json",
        {s: comparisons(rows, NEW_TOWNS) for s, rows in flights.items()},
    )


def replay_shadows():
    card = read(shadow_valleys.CARD)
    cut = card["reviewThreshold"]
    metrics = {m: [] for m in bench.SCENARIOS}
    for town in bench.FRESH:
        truth = bench.refs(town)
        for mode, rows in pack(town).items():
            guarded = {}
            for u, r in rows.items():
                target = r
                if r["swap"] and valley_capture_choice.prefer_other(
                    max(r["bs"], default=None), max(r["scores"], default=None), cut
                ):
                    ix, score = shadow_valleys.select(
                        r["pq"], r["group"], r["dark"], r["prob"], r["scores"], card["policy"]
                    )
                    target = {
                        **r,
                        "bp": r["pq"][ix],
                        "ba": r["anchors"],
                        "bs": score,
                        "bboundary": r["boundary"][ix],
                    }
                guarded[u] = target
            picks = choices(guarded, "v2", {}, cut)
            metrics[mode].append(label_choices(rows, truth, picks, {}))
    write(
        bench.OUT / "guarded-replay.json",
        {
            m: {k: total([v[k] for v in reports]) for k in ("fixed", "live")}
            for m, reports in metrics.items()
        },
    )


def final_review(rows, truth):
    before, after = [], []
    cache = {}
    added = []
    for u, d in rows.items():
        old = d["v2"]["live"]
        swap = d["lighting"]["usedAlternate"] if "lighting" in d else d["swap"]
        candidate = d["shadow"]["live"][:1] if swap and not old else []
        if candidate:
            added.append(u)
        marked = truth[u]["valleys"]
        before.append(supervised(u, d, marked, old, cache))
        after.append(supervised(u, d, marked, old or candidate, cache))
    return dict(roofs=len(rows), before=total(before), after=total(after), added=added)


def decision():
    from .score_shadow_valleys import draws

    real = bench.OUT / "real-flight-drawings.json"
    older = bench.OUT / "other-flight-drawings.json"
    assert digest(real) == read(bench.OUT / "real-flight-seal.json")["drawings"]
    assert digest(older) == read(bench.OUT / "other-flight-seal.json")["drawings"]
    confirmed = {u: d for s in NEW_TOWNS for u, d in bench.refs(s).items()}
    earlier = {u: d for s in bench.FRESH for u, d in bench.refs(s).items()}
    panels = {m: final_review(rows, confirmed) for m, rows in read(real).items()}
    panels["otherFlightReplay"] = final_review(read(older), earlier)
    prior = {s: draws(s) for s in bench.FRESH}
    for m in bench.SCENARIOS:
        panels[m] = final_review({u: r for d in prior.values() for u, r in d[m].items()}, earlier)
    for m, r in panels.items():
        assert (
            r["after"]["false"] <= r["before"]["false"]
            and r["after"]["missed"] <= r["before"]["missed"]
        ), m
    assert panels["cast"]["after"]["coveredM"] > panels["cast"]["before"]["coveredM"]
    # Evaluate the original one-line cap verbatim against the already sealed
    # per-roof order. Two existing suggestions can both be genuine valleys.
    cap = {}
    for m, rows in read(real).items():
        cache = {}
        cap[m] = total(
            [
                supervised(u, r, confirmed[u]["valleys"], r["guarded"]["live"][:1], cache)
                for u, r in rows.items()
            ]
        )
    write(
        bench.OUT / "release.json",
        dict(
            individual=LIGHT_REVIEW_VERSION,
            batch=bench.parent.VERSION,
            panels=panels,
            registeredSingleLineCap=cap,
            pairing="A supplementary suggestion is eligible only if the primary review returned none and the registered, clearer capture clears the individual cutoff. Retain all original individual suggestions and the existing fixed-budget batch policy.",
            postConfirmation="The one-line cap also removed an existing second valley on a Baden roof. The implemented safeguard applies the cap only to additional suggestions. Its real-flight figures are a replay of sealed per-roof choices.",
            fixedBudgetComparison=digest(bench.OUT / "guarded-replay.json"),
        ),
    )


def new_buildings(job):
    tile, spec = job
    town = spec["split"]
    previous = bench.inputs(town)
    roof_ids = {r["id"] for r in previous}
    photo_ids = {r["photo"] for r in previous}
    split = town + "-extra"
    rows, answers = aerial.sample(tile, {**spec, "split": split}, excluded_ids=roof_ids)
    assert not roof_ids.intersection(r["id"] for r in rows) and not photo_ids.intersection(
        r["photo"] for r in rows
    )
    write(bench.WORK / split / "inputs.json", rows)
    write(bench.WORK / split / "answers.json", answers)
    return split, rows


def blind_individual(job):
    town, row = job
    primary, second, poly, graph = roof_inputs(town, row)
    result = {}
    for m, im, other in (("newer", primary, second), ("older", second, primary)):
        r = dict(
            town=town,
            g=row["g"],
            base=bench.drawn(graph),
            primary=row["photo"],
            second=row["pair"]["sha256"],
        )
        for v in ("v2", "released"):
            with bench.bounded_solver():
                response = missing_paths(
                    im,
                    poly,
                    2 * row["g"],
                    graph,
                    [other],
                    2,
                    (0, 0),
                    ranked=True,
                    guarded=v == "released",
                )
            r[v] = [
                dict(points=q["points"], onShadowEdge=0) for q in response["missingValleyPaths"]
            ]
            if v == "released":
                assert response["missingPathModel"] == LIGHT_REVIEW_VERSION
                r["otherCaptureUsed"] = response["lightingReview"]["usedAlternate"]
        result[m] = r
    return row["id"], result


def final_confirm():
    from .. import query_small_eaves as live

    src = bench.OUT / "real-flight-sources.json"
    policy = dict(
        model=LIGHT_REVIEW_VERSION,
        engine=digest(Path(live.__file__)),
        weights=digest(shadow_valleys.CARD),
        release=digest(bench.OUT / "release.json"),
        sources=digest(src),
        enrolment="Use the next 12 valley roofs, 8 raised steps and 8 controls in each previous town, excluding every earlier roof. Test the actual individual reviewer on both physical flights for every accepted pair. These are new buildings in the same geographic tiles.",
    )
    write(bench.OUT / "additional-buildings-policy.json", policy)
    with ProcessPoolExecutor(max_workers=3) as pool:
        roster = dict(pool.map(new_buildings, read(src).items()))
    jobs = [(s, r) for s, rows in roster.items() for r in rows if r["pair"]["accepted"]]
    with ProcessPoolExecutor(max_workers=5) as pool:
        decisions = dict(pool.map(blind_individual, jobs))
    f = bench.OUT / "additional-buildings-drawings.json"
    write(f, decisions)
    write(
        bench.OUT / "additional-buildings-seal.json",
        dict(
            drawings=digest(f),
            policy=digest(bench.OUT / "additional-buildings-policy.json"),
            enrolled=sum(map(len, roster.values())),
            paired=len(jobs),
        ),
    )


def final_grade():
    from .. import query_small_eaves as live

    f = bench.OUT / "additional-buildings-drawings.json"
    seal = read(bench.OUT / "additional-buildings-seal.json")
    policy = bench.OUT / "additional-buildings-policy.json"
    assert (
        digest(f) == seal["drawings"]
        and digest(policy) == seal["policy"]
        and read(policy)["engine"] == digest(Path(live.__file__))
    )
    refs = {s: bench.refs(s + "-extra") for s in NEW_TOWNS}
    data = read(f)
    results = {}
    for m in ("newer", "older"):
        cache = {}
        results[m] = {
            v: total(
                [
                    supervised(
                        u,
                        r[m],
                        refs[r[m]["town"].removesuffix("-extra")][u]["valleys"],
                        r[m][v],
                        cache,
                    )
                    for u, r in data.items()
                ]
            )
            for v in ("v2", "released")
        }
        results[m]["otherCaptureUsed"] = sum(r[m]["otherCaptureUsed"] for r in data.values())
    write(
        bench.OUT / "additional-buildings.json",
        dict(enrolled=seal["enrolled"], paired=len(data), results=results),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=(
            "freeze",
            "grade",
            "confirmation",
            "mark",
            "replay",
            "decision",
            "new-buildings",
            "new-grade",
        ),
    )
    {
        "freeze": freeze,
        "grade": grade,
        "confirmation": confirmation,
        "mark": mark_confirmation,
        "replay": replay_shadows,
        "decision": decision,
        "new-buildings": final_confirm,
        "new-grade": final_grade,
    }[cli.parse_args().action]()
