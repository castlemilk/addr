"""Replay margin context with a check for further sections and collapsed map rings.

Fresh scope scores stand. An unresolved or non-local repair is never accepted.
"""

from collections import defaultdict
from pathlib import Path

import cv2
from shapely import Polygon, from_wkb, from_wkt, get_parts, make_valid

from . import scope_eave_routing as scope
from .reserve_eave_routing import OUT, digest, old, read, save


def safe_parts(near, g):
    """Only disregard a zero-area remnant well away from the proposed roof.
    Never drop a polygon or replace an ambiguous self-crossing boundary.
    """
    clean = []
    debris = []
    for q in near:
        if q.is_valid:
            clean.append(q)
            continue
        if q.geom_type != "Polygon":
            return None
        bits = get_parts(make_valid(q))
        areas = [v for v in bits if v.geom_type == "Polygon"]
        scraps = [
            v
            for v in bits
            if v.geom_type in ("Point", "LineString", "MultiLineString", "MultiPoint")
        ]
        if (
            len(areas) != 1
            or not scraps
            or len(scraps) + 1 != len(bits)
            or abs(areas[0].area - q.area) * g * g > 1e-7
            or not q.exterior.is_simple
            or not areas[0].exterior.equals(q.exterior)
        ):
            return None
        clean.append(areas[0])
        debris.extend([*scraps, areas[0]])
    return clean, debris


def contact(p, near, rgb, g):
    result = safe_parts(near, g)

    def hold(reason):
        return dict(status="separate", reason=reason, envelope=None)

    if result is None:
        return hold("unresolved neighbouring geometry")
    clean, debris = result
    view = scope.engine.compare(p, clean, rgb, g)
    if view["envelope"] is None:
        return view
    env = Polygon(view["envelope"])
    if any(env.distance(t) * g <= 0.6 for t in debris):
        return hold("malformed geometry at contact")
    for j, q in enumerate(clean):
        if j == view["partner"]:
            continue
        if (
            q.area > 0.35 * p.area
            and q.distance(env) * g < 0.15
            and q.boundary.intersection(env.boundary.buffer(0.15 / g)).length * g >= 2
        ):
            return hold("check full row beyond this pair")
    return dict(**view, isolated=bool(debris))


def replay(rows, folder, cache):
    alloc = read(folder / "allocation.json")["items"]
    sites = defaultdict(list)
    for c, a in zip(rows, alloc, strict=True):
        if c["uid"] != a["uid"]:
            raise ValueError("Stale allocation")
        rgb = old.base.photo(cache / "blind" / (a["code"] + ".png"), a["sha"])
        sites[a["site"]].append((a, rgb, []))
    result = {}
    for site, items in sites.items():
        needs = [
            entry
            for entry in items
            if next(r for r in rows if r["uid"] == entry[0]["uid"])["context"]
        ]
        if needs:
            print("Replaying", site)
            scope.context(site, needs)
        for a, rgb, extra in items:
            p = from_wkt(a["wkt"])
            near = [from_wkb(w) for w in a["neighbours"]] + [q for _, _, q in extra]
            c = next(r for r in rows if r["uid"] == a["uid"])
            if c["context"] != [dict(uid=uid, margin=m) for uid, m, _ in extra]:
                raise ValueError("Changed border sources")
            view = contact(p, near, rgb, scope.G)
            if view["envelope"] and view["partner"] >= len(a["neighbours"]):
                view["secondId"] = extra[view["partner"] - len(a["neighbours"])][0]
            result[c["code"]] = view
    return result


def main():
    cv2.setNumThreads(1)
    if scope.signature() != read(scope.LOCK):
        raise ValueError("Changed scope lock")
    rows = read(scope.FROZEN)
    answers = {k: replay(rows[k], *where) for k, where in scope.SETS.items()}
    save(
        OUT / "contact.json",
        dict(
            replayOnly=True,
            parent=digest(scope.LOCK),
            source=digest(Path(__file__)),
            results=answers,
        ),
    )
    report = {}
    for key, items in rows.items():
        for c in items:
            c["partition"] = c["action"]["envelope"]
            c["action"] = answers[key][c["code"]]
            if c["partition"] != c["action"]["envelope"]:
                print(key, c["code"], c["action"]["reason"])
        report[key] = scope.evaluate(items, *scope.SETS[key])
    save(
        OUT / "contact-score.json",
        dict(replayOnly=True, source=digest(OUT / "contact.json"), results=report),
    )


if __name__ == "__main__":
    main()
