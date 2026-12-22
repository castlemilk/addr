"""Re-evaluate using the identical target baseline and a frozen parent stage."""

from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt, set_precision
from shapely.geometry import Polygon

from .check_step_chain import key, measure, totals
from .replay_roof_turns import infer
from .train_roof_turns import CACHE, OUT, PRIOR, digest, read, split_check, write


def archive():
    prepared = read(CACHE / "baseline.json")
    parent = read(PRIOR / "challenge.json")
    if (
        parent["source"] != digest(PRIOR / "model.json")
        or parent["earlier"] != prepared["earlier"]
        or prepared["earlier"] != digest(PRIOR.parent / "challenge.json")
        or parent["split"] != split_check()
    ):
        raise ValueError("Changed survey baseline")
    pairs = list(zip(prepared["rows"], parent["trials"], strict=True))
    if any(key(a) != key(b) for a, b in pairs):
        raise ValueError("Changed case order")
    return pairs


def inputs(pairs):
    for i, (row, prior) in enumerate(pairs):
        if row["protected"] or row["previous"]:
            continue
        old = prior["evidence"]
        if old and (old["route"] != "profile" or len(old["height"]) <= 3):
            continue
        path = Path(row["image"]["path"])
        if digest(path) != row["image"]["sha256"]:
            raise ValueError("Stale aerial")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        p = from_wkt(row["old"])
        parent = Polygon(prior["outline"]) if prior["outline"] else None
        yield i, (p, rgb, row["g"], parent)


def groups(cases):
    stairs = [r for r in cases if r["kind"] == "stairs"]
    canopy = [r for r in cases if r["kind"] == "canopy"]
    green = [r for r in stairs if r["foliage"] > 0.10]
    return dict(stairs=totals(stairs), green=totals(green), canopy=totals(canopy))


def whole_roof(before, after):
    """A local patch hit can coincide with losing a larger piece elsewhere."""
    return dict(
        missingChangeM2=after["missing"] - before["missing"],
        extraChangeM2=after["extra"] - before["extra"],
        overlapPoints=100 * (after["iou"] - before["iou"]),
        improved=after["hit"]
        and not after["false"]
        and after["iou"] > before["iou"]
        and after["missing"] < before["missing"],
    )


def explain(pairs, cases):
    """After scoring only, inspect the side whose steps were hidden.

    Force the best connected pair for this side, ignoring support and
    confidence. It is a diagnostic and never goes back into predictions.
    """
    from ..roof_level_support import segments
    from ..roof_step_chain import frame, join_sides, pixels, profiles, supported
    from ..roof_turns import adjust, evidence, probability, proposed, turn_fields
    from .check_wing_edges import attempts
    from .train_roof_turns import device, profile_net, weights

    photos = []
    pending = []
    for (x, _), case in zip(pairs, cases, strict=True):
        if case["kind"] != "stairs" or case["after"]["hit"]:
            continue
        if x["protected"] or x["previous"]:
            case["diagnosis"] = dict(reason="protected outline")
            continue
        path = Path(x["image"]["path"])
        if digest(path) != x["image"]["sha256"]:
            raise ValueError("Changed diagnostic photo")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        g = x["g"]
        ref = from_wkt(x["reference"])
        p = from_wkt(x["old"])
        side = next(z for k, i, z in attempts(ref, rgb, g, 0) if k == "stairs" and i == x["vertex"])
        if not side.equals_exact(p, 1.0e-4):
            raise ValueError("Wrong diagnostic edge")
        a = np.asarray(p.exterior.coords[:-1])
        photos.append(pixels(rgb, g, a))
        pending.append((case, rgb, g, ref, p, a))
    if not pending:
        return
    dev = device()
    field = turn_fields(
        weights().to(dev),
        photos,
        np.maximum(-16, np.log(profiles(profile_net().to(dev), photos) + 1e-8)),
    )
    limit = read(OUT / "model.json")["limit"]
    head = read(OUT / "selector.json")
    for (case, rgb, g, ref, p, a), f in zip(pending, field, strict=True):
        q, basis = frame(a, g)
        ls = (segments(rgb, g) - a[0]) @ basis.T * g
        args = (q, ls, basis, a[0], g, rgb, p)
        if not len(ls):
            case["diagnosis"] = dict(reason="no straight edges")
            continue
        _, why = proposed(f, *args, limit)
        fit, _ = proposed(f, *args, limit, inspect_fit=True)
        if not 3.6 <= q[1, 0] <= 29:
            why = "width"
        elif join_sides(q, q[:2]) is None:
            why = "adjacent sides"
        elif supported(q, ls) > 0.65:
            why = "straight support"
        elif f[1].max() < 0.45:
            why = "weak return"
        record = {}
        if fit:
            poly, ev = adjust(*args, *fit)
            metrics = measure(ref, p, poly, g)
            record["forced"] = metrics
            record["wholeRoof"] = whole_roof(case["after"], metrics)
            record["hypothesis"] = list(poly.exterior.coords)
            if why == "proposed":
                features = evidence(*args[:-1], ev)
                score = probability(features, head)
                record["score"] = score
                if features["end"] < max(0.25, 2 * g):
                    why = "short corner"
                elif score <= head["cutoff"]:
                    why = "selector"
                else:
                    why = "competing sides"
        case["diagnosis"] = dict(reason=why, **record)


def check():
    pairs = archive()
    forecasts = dict(infer(inputs(pairs)))
    cases = []
    for i, (row, prior) in enumerate(pairs):
        g = row["g"]
        start = from_wkt(row["start"])
        p = from_wkt(row["reference"])
        base = Polygon(prior["outline"]) if prior["outline"] else from_wkt(row["old"])
        after, evidence = forecasts.get(i) or (base, None)

        def stable(geom, g=g):
            return set_precision(geom, 0.0001 / g)

        previous = prior["after"]
        new = measure(p, start, after, g)
        verified = measure(stable(p), stable(start), stable(after), g)
        if not all(verified[k] == new[k] for k in ("hit", "false")):
            raise ValueError("Numerically ambiguous case")
        cases.append(
            dict(
                id=row["id"],
                vertex=row["vertex"],
                kind=row["kind"],
                foliage=prior["foliage"],
                before=previous,
                after=new,
                checked=verified,
                evidence=evidence,
                outline=list(after.exterior.coords) if evidence else None,
            )
        )
    for case in cases:
        if case["evidence"]:
            case["wholeRoof"] = whole_roof(case["before"], case["after"])
    explain(pairs, cases)
    summary = groups(cases)
    print(summary)
    write(
        OUT / "challenge.json",
        dict(
            trials=cases,
            totals=summary,
            earlier=digest(PRIOR / "challenge.json"),
            split=read(PRIOR / "challenge.json")["split"],
            source=digest(OUT / "model.json"),
            selector=digest(OUT / "selector.json"),
        ),
    )


if __name__ == "__main__":
    check()
