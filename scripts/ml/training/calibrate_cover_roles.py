"""Pick a primary wall threshold with the existing development set. Report ablations."""

import itertools
from pathlib import Path

from shapely import from_wkt

from .. import roof_cover_route as route
from . import collect_cover_options as data
from .reserve_contact_check import digest, prev, read, write
from .reserve_cover_roofs import CACHE, OUT, jobs
from .score_lower_sections import measure


def signature():
    return [
        digest(Path(f))
        for f in (
            __file__,
            route.__file__,
            CACHE / "validation-options.json",
            OUT / "fit.json",
            OUT / "appearance.json",
        )
    ]


def variants(p, b, offers, rule, g=0.125):
    # The comparison with type-blind selection retains the same distance and
    # scoring checks. It allows a shallow or unanchored patch to join on its own.
    raw = b
    if not b:
        for q in sorted(offers, key=route.support, reverse=True):
            if not (
                q["strong"]
                and q["whole"] >= rule["whole"]
                and route.support(q) >= rule["score"]
                and q["eave"] >= 0.45
                and q["returns"] >= 0.45
                and q["contact"] >= 0.70
                and q["area"] >= 18
            ):
                continue
            raw = route.assemble(p, [q], g)
            if raw:
                break
    single = route.evaluate(p, b, offers, g, dict(rule, pair=2.0))
    choice = route.evaluate(p, b, offers, g, rule)
    return dict(previous=b, untyped=raw, single=single, roles=choice)


def main():
    if (OUT / "locked.json").exists():
        raise ValueError("Trial already frozen")
    training = set(read(OUT / "fit.json")["roofs"])
    rows = data.load("validation")
    refs = [r for job in jobs("validation") for r in prev.labels(job[1], job[2])]
    cases = []
    for r, ref in zip(rows, refs, strict=True):
        if r["uid"] != ref["uid"] or r["uid"] in training:
            raise ValueError("Bad split")
        if not r["baseline"] and not any(
            q["whole"] >= 0.35 and route.support(q) >= 0.40 for q in r["offers"]
        ):
            continue
        cases.append((from_wkt(r["p"]), r, from_wkt(ref["reference"])))

    def score(rule):
        results = []
        for p, r, ref in cases:
            draft = route.evaluate(p, r["baseline"], r["offers"], 0.125, rule)
            results.append(measure(p, ref, draft, 0.125, []))
        return dict(
            rule=rule,
            match=sum(q["recovered"] for q in results),
            false=sum(q["false"] for q in results),
            covered=sum(q["matchedM2"] for q in results),
            outside=sum(q["excessM2"] for q in results),
        )

    # The weak secondary option is explicitly a review-only experiment.
    # Require stronger evidence before drawing a single extension.
    grid = [
        score(dict(score=s, whole=w, depth=3.0, offset=d, pair=0.06))
        for s, w, d in itertools.product(
            (0.40, 0.45, 0.50, 0.55, 0.6), (0.35, 0.40, 0.45, 0.50), (0.25, 0.35, 0.50)
        )
    ]

    def criterion(r):
        q = r["rule"]
        return (
            r["match"] - 2 * r["false"],
            r["covered"] - r["outside"],
            q["score"],
            q["whole"],
            -q["offset"],
        )

    best = max(grid, key=criterion)
    print("validation", best, flush=True)
    mode = {}
    for p, r, ref in cases:
        for k, v in variants(p, r["baseline"], r["offers"], best["rule"]).items():
            m = measure(p, ref, v, 0.125, [])
            s = mode.setdefault(k, dict(chosen=0, match=0, false=0, covered=0.0, outside=0.0))
            for name, key in [
                ("chosen", "changed"),
                ("match", "recovered"),
                ("false", "false"),
                ("covered", "matchedM2"),
                ("outside", "excessM2"),
            ]:
                s[name] += m[key]
    print(mode, flush=True)
    write(
        OUT / "policy.json",
        dict(
            selected=best["rule"],
            grid=grid,
            proposals=mode,
            validation=len({r["uid"] for r in rows}),
            signature=signature(),
        ),
    )


def rule():
    entry = read(OUT / "policy.json")
    if signature() != entry["signature"]:
        raise ValueError("Stale policy")
    return entry["selected"]


if __name__ == "__main__":
    main()
