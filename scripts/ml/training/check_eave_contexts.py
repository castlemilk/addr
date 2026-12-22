"""Independent stress test on held-out roofs and archived shop evidence.

One curved disturbance per building. No RGB edits. Freeze the two predictions
before joining the survey reference. Shared-lot marks serve only as vetoes.
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon, shape

from ..roof_canopy import greenery
from ..roof_eave_continuity import assess_breaks, options
from ..roof_level_support import mag, sample, segments
from ..roof_missing_wings import unit
from ..roof_turn_endpoints import finish
from ..roof_wing_edges import refit
from . import check_wing_edges as wing
from . import replay_turn_selection as last
from .check_step_chain import measure
from .replay_eave_continuity import frozen
from .replay_roof_turns import infer as turns
from .replay_step_chain import infer as steps
from .train_eave_continuity import OUT, PREVIOUS, WORK, digest, read, roster, survey, write


def disturbance(p, rgb, g, seed):
    a = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        a = a[::-1]
    rng = np.random.default_rng(seed + 354239)
    choices = []
    sign = int(rng.choice([-1, 1]))
    for i in rng.permutation(len(a)):
        ring = np.roll(a, -i, axis=0)
        length = mag(ring[1] - ring[0]) * g
        if length < 5.5:
            continue
        u = unit(ring[1] - ring[0])
        v = u[::-1] * [-1, 1]
        # Curved errors with a skewed apex and an independent small offset
        # at each end. Include both large setbacks and short roof runs.
        width = rng.uniform(0.31, 0.74) * min(length, 24)
        start = rng.uniform(0.5, length - width - 0.5)
        t = np.linspace(0, 1, 8)
        h = rng.uniform(0.95, min(4.4, width * 0.76))
        slip = rng.uniform(-0.16, 0.16, 2)
        arc = h * sign * np.sin(np.pi * t ** rng.uniform(0.66, 1.53)) ** 0.63
        pts = (
            ring[0]
            + ((start + width * t[:, None]) * u + (arc + np.interp(t, [0, 1], slip))[:, None] * v)
            / g
        )
        if pts.min() <= 1 or (pts >= np.array(rgb.shape[:2][::-1]) - 1).any():
            continue
        cand = Polygon(np.vstack([ring[0], pts, ring[1:]]))
        if (
            not cand.is_valid
            or cand.area < 0.65 * p.area
            or cand.symmetric_difference(p).area * g * g < 1
        ):
            continue
        grid = (
            ring[0]
            + ((start + width * t[:, None, None]) * u + v * np.linspace(-1.6, 1.6, 15)[:, None]) / g
        )
        pixel = sample(rgb, grid)
        green = float(greenery(pixel).mean())
        dark = float((pixel.mean(-1) < 0.22).mean())
        choices.append(
            (
                green + dark,
                cand,
                dict(
                    green=green,
                    dark=dark,
                    context="green" if green >= 0.16 else "dark" if dark >= 0.25 else "clear",
                    error="missing" if sign == 1 else "excess",
                    sides=len(a),
                ),
            )
        )
    return max(choices, key=lambda t: t[0])[1:] if choices else (None, None)


def pairs():
    used = {r["id"] for r in read(PREVIOUS / "challenge.json")["trials"]}
    for group in ("confirmation", "unseen"):
        for _, row in roster(group):
            source = row["input"]
            if source["id"] in used:
                continue
            data = survey(row)
            if not data or row["reference"]["policy"] not in ("intact", "separate"):
                continue
            p, _, rgb, g, seed = data
            cand, info = disturbance(p, rgb, g, seed)
            if cand is not None:
                yield source["id"], (cand, rgb, g), (source, p, info)


def prior_predictions(batch, model):
    """Replay the previous cascade, including its protected decisions."""
    answers = {}
    eligible = {}
    for k, (p, rgb, g) in batch.items():
        ls = segments(rgb, g)
        _, patches = wing.prior.compare(p, rgb, g, ls)
        if patches:
            answers[k] = (wing.prior.base.envelopes(p, patches)["projected"], "protected")
            continue
        q = refit(p, rgb, g, wing.params, ls)
        if q:
            answers[k] = (q[0], "earlier")
            continue
        eligible[k] = (p, rgb, g)
    first = dict(steps((k, (*data, (), None)) for k, data in eligible.items()))
    for k, r in first.items():
        if r:
            answers[k] = (r[0], "profile")
    review = (
        (k, (*data, first[k][0] if first[k] else None))
        for k, data in eligible.items()
        if not first[k] or (first[k][1]["route"] == "profile" and len(first[k][1]["height"]) > 3)
    )
    for k, r in turns(review):
        if r:
            answers[k] = (r[0], "turns")
    for k, items in last.scan((k, v) for k, v in eligible.items() if k not in answers):
        answer = finish(*eligible[k], items, model)
        if answer:
            answers[k] = (answer[0], "selection")
    return answers


def predict():
    model = frozen()
    wing.start()
    previous = read(PREVIOUS / "model.json")

    def batch(keys):
        initial = prior_predictions(keys, previous)
        for k, (p, rgb, g) in keys.items():
            q, route = initial.get(k, (p, None))
            answer = None if route else assess_breaks(q, rgb, g, model)
            yield (
                k,
                dict(
                    prior=route,
                    start=list(p.exterior.coords),
                    before=list(q.exterior.coords),
                    after=list((answer[0] if answer else q).exterior.coords),
                    evidence=answer[1] if answer else None,
                ),
            )

    from itertools import islice

    stream = ((uid, data) for uid, data, _ in pairs())
    results = {}
    while rows := dict(islice(stream, 100)):
        results.update(batch(rows))
        print("held-out roofs", len(results))
    write(WORK / "contexts.json", dict(model=digest(OUT / "model.json"), results=results))


def metrics(p, start, q, g, error):
    if error == "missing":
        return measure(p, start, q, g)
    # For excess, measure removal precision and recall against the lost
    # background. A true roof pixel cut away is an error.
    excess = start.difference(p)
    cut = start.difference(q)
    ok = excess.intersection(cut).area
    score = measure(p, start, q, g)
    score.update(
        hit=ok >= 0.65 * max(cut.area, excess.area),
        false=cut.area * g * g > 0.01 and ok < 0.65 * cut.area,
        share=ok / excess.area,
    )
    return score


def groups(rows):
    result = {}
    for key, subset in {
        "all": rows,
        **{
            k: [r for r in rows if r["context"] == k or r["error"] == k]
            for k in ("dark", "green", "clear", "missing", "excess")
        },
        "simple": [r for r in rows if r["sides"] <= 4],
        "complex": [r for r in rows if r["sides"] >= 9],
    }.items():
        if not subset:
            continue
        data = dict(
            n=len(subset),
            worse=sum(r["after"]["iou"] < r["before"]["iou"] - 1.0e-7 for r in subset),
        )
        for k in ("before", "after"):
            data[k] = dict(
                misses=sum(not r[k]["hit"] for r in subset),
                false=sum(r[k]["false"] for r in subset),
                overlap=float(np.mean([r[k]["iou"] for r in subset])),
                missing=sum(r[k]["missing"] for r in subset),
                extra=sum(r[k]["extra"] for r in subset),
            )
        result[key] = data
        print(
            key,
            data["n"],
            data["worse"],
            [
                (data[k]["misses"], data[k]["false"], round(100 * data[k]["overlap"], 2))
                for k in ("before", "after")
            ],
        )
    return result


def score():
    data = read(WORK / "contexts.json")
    if data["model"] != digest(OUT / "model.json"):
        raise ValueError("Wrong frozen forecasts")
    rows = []
    for uid, (start, _, g), (source, p, info) in pairs():
        result = data["results"].pop(uid)
        if not start.equals_exact(Polygon(result["start"]), 1.0e-7):
            raise ValueError("Different input")
        row = dict(
            id=uid,
            photo=source["image"],
            **info,
            prior=result["prior"],
            evidence=result["evidence"],
        )
        for name in ("before", "after"):
            q = Polygon(result[name])
            row[name] = metrics(p, start, q, g, row["error"])
        rows.append(row)
    if data["results"]:
        raise ValueError("Missing tests")
    write(
        OUT / "contexts.json",
        dict(
            model=data["model"],
            predictions=digest(WORK / "contexts.json"),
            trials=rows,
            totals=groups(rows),
        ),
    )


def brice_rows(model):
    from shapely.ops import unary_union

    from ..mooroolbark_fieldwork import pixel_parts
    from .common import pixel_size_m

    src = read(Path(".run/mooroolbark-brice91-20261121/traces.json"))
    scene = Path("data/scenes") / src["scene"]
    frame = read(scene / "latest.json")
    photo = scene / (src["sourceImageSha256"] + ".png")
    if digest(photo) != src["sourceImageSha256"] or frame["image_sha256"] != digest(photo):
        raise ValueError("Brice source changed")
    rgb = cv2.imread(str(photo))[:, :, ::-1].copy()
    g = pixel_size_m(frame)
    roofs = {k: Polygon(src[k]["ring"]) for k in ("north", "south")}
    units = {}
    for name in ("roof-portions", "southern-portions"):
        data = read(Path("docs/mooroolbark-brice91") / (name + ".geojson"))
        for item in data["features"]:
            props = item["properties"]
            if props["role"] == "unit-portion":
                unit_id = int(props["unit"])
                if unit_id in units:
                    raise ValueError("Duplicate unit")
                units[unit_id] = unary_union(pixel_parts(shape(item["geometry"]), frame))
    if set(units) != set(range(1, 15)):
        raise ValueError("Incomplete shop coverage")
    for side, p in roofs.items():
        group = [lot for i, lot in units.items() if (i <= 8) == (side == "north")]
        other = roofs["south" if side == "north" else "north"]
        result = assess_breaks(
            p, rgb, g, model, seams=[z.boundary for z in group], neighbours=[other]
        )
        q = result[0] if result else p
        count = Counter()
        for part in group:
            old = p.intersection(part).area * g * g
            new = q.intersection(part).area * g * g
            if old < 1 or part.difference(p).area * g * g > 0.02:
                raise ValueError("Unbound unit allocation")
            count.update(
                dict(
                    before=1,
                    after=int(new >= 1),
                    lost=int(new < 1),
                    different=int(abs(new - old) > 0.001),
                )
            )
        print("91–111 Brice", side, count)
        yield dict(
            site=side,
            address="91–111 Brice Avenue · " + side,
            photo=str(photo),
            sha=digest(photo),
            count=dict(count),
            changed=not q.equals_exact(p, 1.0e-6),
            before=list(p.exterior.coords),
            after=list(q.exterior.coords),
            lots=[list(z.exterior.coords) for z in group if z.geom_type == "Polygon"],
            distinct=len({z.normalize().wkb for z in group}),
            candidates=len(list(options(p, rgb, g))),
        )


def setbacks():
    """Partly bevel real returns on evaluation buildings. Do not bridge them."""
    model = frozen()
    trials = []
    for key, (p, rgb, g) in last.controls():
        for gap in options(p, rgb, g):
            if not gap.structured:
                continue
            # Simulate a partially obscured corner by replacing one vertex
            # by two points along the true legs. Keep the opposing turn.
            xy = np.asarray(p.exterior.coords[:-1])
            for k in [2, -3]:
                i = mag(xy - gap.path[k]).argmin()
                a = np.roll(xy, -i, axis=0)
                vectors = a[[-1, 1]] - a[0]
                changed = a[0] + vectors * np.array([[0.48], [0.38]])
                altered = Polygon(np.vstack([changed, a[1:]]))
                if not altered.is_valid or altered.symmetric_difference(p).area * g * g < 0.05:
                    continue
                result = assess_breaks(altered, rgb, g, model)
                q = result[0] if result else altered
                trials.append(
                    dict(
                        id=key,
                        kind="recess" if gap.fill else "wing",
                        changed=bool(result),
                        before=p.intersection(altered).area / p.union(altered).area,
                        after=p.intersection(q).area / p.union(q).area,
                        options=len(list(options(altered, rgb, g))),
                    )
                )
    print(
        "bevelled",
        len(trials),
        "on",
        len({r["id"] for r in trials}),
        "proposed",
        sum(t["changed"] for t in trials),
        "worse",
        sum(t["before"] > t["after"] for t in trials),
    )
    write(OUT / "setbacks.json", dict(model=digest(OUT / "model.json"), trials=trials))


def commercial():
    root = Path(".run/mooroolbark-fresh-shared-20261121")
    archive = read(root / "audit/choice-freeze.json")
    ctx = read(root / "audit/contexts.json")
    meta = read(root / "wide/READY.json")["cases"]
    live = read(root / "audit/scores-live.json")
    model = frozen()
    results = []
    for key in "ABC":
        site = ctx[key]
        path = root / "wide" / (key + ".png")
        if digest(path) != meta[key]["sha256"]:
            raise ValueError("Wrong commercial source")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        entry = archive["final"][key]
        p = Polygon(entry["ring"], entry["holes"])
        g = site["pitch"]
        origin = site["wide"][:2]
        lots = {
            uid: translate(shape(item["g"]), -origin[0], -origin[1])
            for uid, item in site["lotRecords"].items()
        }
        seams = [z.boundary for z in lots.values()]
        result = assess_breaks(p, rgb, g, model, seams=seams)
        q = result[0] if result else p
        count = Counter()
        for uid, lot in lots.items():
            old = live["sites"][key]["byProperty"][uid]["areaM2"]["after"]
            if abs(p.intersection(lot).area * g * g - old) > 0.001:
                raise ValueError("Different reference lot coverage")
            new = q.intersection(lot).area * g * g
            count.update(
                dict(
                    before=int(old >= 1),
                    after=int(new >= 1),
                    lost=int(new < 1 <= old),
                    different=int(abs(new - old) > 0.001),
                )
            )
        results.append(
            dict(
                site=key,
                address=site["address"],
                photo=str(path),
                sha=digest(path),
                count=dict(count),
                changed=not q.equals_exact(p, 1.0e-6),
                before=list(p.exterior.coords),
                after=list(q.exterior.coords),
                lots=[
                    list(lot.exterior.coords) for lot in lots.values() if lot.geom_type == "Polygon"
                ],
                distinct=len({z.normalize().wkb for z in lots.values()}),
                candidates=len(list(options(p, rgb, g))),
            )
        )
        print(site["address"], count, results[-1]["candidates"])
    results.extend(brice_rows(model))
    write(
        OUT / "commercial.json",
        dict(
            sites=results,
            model=digest(OUT / "model.json"),
            archive=digest(root / "audit/choice-freeze.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "score", "commercial", "setbacks"])
    globals()[parser.parse_args().action]()
