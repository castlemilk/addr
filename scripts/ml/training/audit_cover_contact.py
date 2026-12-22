"""Read-only judge by default. --html rebuilds only the local visual review."""

import argparse
import base64
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import Point, from_wkt

from .. import roof_surface_components as surface
from . import score_cover_contact as score
from .freeze_cover_contact import (
    MODES,
    NAME,
    OUT,
    baseline,
    data,
    digest,
    jobs,
    parent,
    plan,
    read,
)

ORDER = [
    "BEB17CBA",
    "B6455A8E",
    "6A88A92B",
    "C97FFA2C",
    "E4E996D0",
    "7A4B1A39",
    "15401FCE",
    "DD972CD7",
    "39D2EB5D",
]


def verify_csv(rows):
    with (OUT / "scores.csv").open() as file:
        for r, saved in zip(rows, csv.DictReader(file), strict=True):
            flat = {k: str(v) for k, v in r.items() if k not in (*MODES, "starting")}
            flat.setdefault("reason", "")
            flat.update({m + "_" + k: str(v) for m in MODES for k, v in r[m].items()})
            if flat != saved:
                raise ValueError(("Changed paired result", r["group"], r["index"]))


def replay():
    score.verify()
    report = read(OUT / "report.json")
    if report["stamp"] != digest(score.LOCK):
        raise ValueError("Wrong run")
    fit = read(OUT / "fit.json")
    seen = {k: set(fit[k]) for k in ("ids", "photos", "tiles")}
    if Counter(g for groups in score.COHORTS.values() for g in groups) != Counter(score.GROUPS):
        raise ValueError("Missing or duplicate group")
    archive = {(r["group"], r["index"]): r["after"] for r in read(parent.CACHE / "scored.json")}
    rows = []
    for g in score.GROUPS:
        src = [a for j in jobs(g) for a in data.inputs(j)[0]]
        parent.last.base.first.check_split(src, seen)
        batch = score.judge(g, archive)
        if len(batch) != len(src):
            raise ValueError("Number of trials changed")
        rows.extend(batch)
    verify_csv(rows)
    if len(set((r["uid"], r["kind"]) for r in rows)) != len(rows):
        raise ValueError("Duplicate building trial")
    for name, groups in score.COHORTS.items():
        sub = [r for r in rows if r["group"] in groups]
        if report[name] != score.summarise(sub):
            raise ValueError("Different saved summary for " + name)
    fresh = [r for r in rows if r["group"] == NAME]
    automatic = [
        {**r, **{m: r["before"] if r["auto"] else r["starting"] for m in MODES}} for r in fresh
    ]
    if score.summarise(automatic)["before"] != report["newAutomatic"]:
        raise ValueError("Automatic score mismatch")
    return rows


def decision(fresh, replay, mode):
    issues = []
    if fresh[mode]["misses"] >= fresh["before"]["misses"]:
        issues.append("no fresh reduction in misses")
    for name, group in [("fresh", fresh), ("replay", replay)]:
        for field in ["newFalse", "lost", "joins"]:
            n = group[mode][field]
            if n:
                issues.append(f"{name} {field} {n}")
    return issues


def audit(rows):
    groups = {
        key: score.summarise([r for r in rows if (r["group"] == NAME) == new])
        for key, new in [("fresh", True), ("replay", False)]
    }
    for name, group in groups.items():
        print(name, group["buildings"], "buildings", group["omissions"], "omissions")
        for m in MODES:
            r = group[m]
            print(
                f"{m:14} {r['misses']} misses  {r['false']} false  {r['iou']:.3%} IoU  {r['joins']} joins"
            )
    residual = Counter()
    for r in rows:
        if r["group"] != NAME or "reason" not in r:
            continue
        reason = r["reason"]
        if reason == "no matching proposal":
            reason = "wrong shape" if r["candidate"] else "no proposal"
        residual[reason] += 1
    if sum(residual.values()) != groups["fresh"]["contact"]["misses"]:
        raise ValueError("Unaccounted misses")
    print("Fresh residuals", dict(residual))
    result = {m: decision(**groups, mode=m) for m in MODES[1:]}
    for mode, issues in result.items():
        print(mode, "HOLD" if issues else "review", ", ".join(issues))
    return groups, residual, result


def depth_profile(z, points, g):
    """Read across the entire proposed section on 25 transects, wall to far side."""
    a, b, c, d = np.asarray(points)[:4]
    length = np.linalg.norm(b - a) * g
    if length < 1:
        return None
    dist = np.arange(-1.5, length + 2, 0.25)
    t = np.linspace(0.12, 0.88, 25)[:, None]
    start = a + (d - a) * t
    end = b + (c - b) * t
    xy = start[:, None] + (end - start)[:, None] * dist[None, :, None] / length
    if ((xy < 0) | (xy >= np.array(z.shape[::-1]) - 1)).any():
        return None
    heights = np.median(surface.samples(z, xy), axis=0)
    if not np.isfinite(heights).all():
        return None
    return dict(length=round(float(length), 2), m=(heights - heights[-1]).round(2).tolist())


def profile(j, i, a, rgb, p, pick):
    if not pick or "part" not in pick or "path" not in j[-1]:
        return None
    points = pick["part"]
    if len(points) not in (4, 5):
        return None
    # An attached cover can overhang the end of its parent wall.
    samples = np.linspace(points[0], points[3], 11)
    if sum(p.boundary.distance(Point(v)) < 0.01 for v in samples) < 4:
        return None
    raw = data.collected(j)[i]
    if raw["uid"] != a["uid"]:
        raise ValueError("Different surface crop")
    z = surface.runs.wall.grid(rgb, data.G, data.raster(j[-1]), raw["origin"], 0.5)
    grid, _ = surface.register(p, z, data.G)
    return depth_profile(grid, points, data.G)


def figures(rows):
    blind = read(OUT / "blind-review.json")
    reviews = {
        r["uid"]: dict(r, code=k)
        for key in ["initial", "alternatives"]
        for k, r in blind[key].items()
    }
    used = set()
    for g in score.GROUPS:
        cases = [r for r in rows if r["group"] == g]
        prior = plan(g)
        chosen = read(OUT / (g + ".json"))
        pos = 0
        for j in jobs(g):
            src, _, folder = data.inputs(j)
            labels = read(score.ROOT / (j[1] + "-labels.json"))
            for i, (a, t) in enumerate(zip(src, labels, strict=True)):
                r = cases[pos]
                key = str(pos)
                pos += 1
                uid = a["uid"]
                short = uid[3:11]
                if not uid == t["uid"] == r["uid"] or t["kind"] != r["kind"]:
                    raise ValueError("Pair mismatch")
                record = chosen.get(key, {})
                comparison = any(m in record for m in MODES[1:])
                comment = reviews.get(short)
                if (
                    comment
                    and "index" in comment
                    and (g, r["index"]) != (comment["group"], comment["index"])
                ):
                    comment = None
                if (
                    comment
                    and "index" not in comment
                    and (short == "E4E996D0") != (t["kind"] == "intact")
                ):
                    comment = None
                if not (
                    comparison
                    or comment
                    or (g == NAME and (r["kind"] == "level" or r["before"]["false"]))
                ):
                    continue
                base = record.get("before") or prior.get(key)
                rgb = baseline.photo(a, folder)
                image = folder / (uid + ".png")
                if comment:
                    sha = digest(image) if "index" in comment else a["sha"]
                    if sha != comment["sha"] or short in used:
                        raise ValueError("Wrong review image")
                    used.add(short)
                d = record.get("contact") or record.get("relaxed")
                p = from_wkt(a["p"])
                border = list(p.exterior.coords)
                out = {
                    m: (record.get(m) or base or {"outline": border})["outline"] for m in MODES
                }
                out["survey"] = list(from_wkt(t["reference"]).exterior.coords)
                label = r.get("reason", "")
                if label == "no matching proposal":
                    label = "wrong shape" if r["candidate"] else "no proposal"
                yield dict(
                    uid=short,
                    profile=profile(j, i, a, rgb, p, d or base),
                    photo=base64.b64encode(image.read_bytes()).decode(),
                    size=rgb.shape[:2][::-1],
                    tile=r["tile"],
                    kind=r["kind"],
                    fresh=g == NAME,
                    scores={m: r[m] for m in MODES},
                    outlines=out,
                    review=comment,
                    reason=label,
                    change=bool(record.get("corroborated")),
                    alt="relaxed"
                    if "relaxed" in record and not record.get("contact")
                    else "contact",
                    part=d["part"] if d else None,
                )
    if used != set(reviews):
        raise ValueError("Incomplete blind review")


def build(rows, groups, residual):
    cards = sorted(
        figures(rows),
        key=lambda v: (
            ORDER.index(v["uid"])
            if v["uid"] in ORDER
            else 12
            if v["review"]
            else 14
            if v["part"]
            else 16
        ),
    )
    page = Path(__file__).with_name("cover_contact.html").read_text()
    payload = dict(cases=cards, groups=groups, misses=residual)
    (OUT / "index.html").write_text(
        page.replace("__DATA__", json.dumps(payload, allow_nan=False))
    )
    print(len(cards), "visual checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", action="store_true")
    parser.add_argument("--require-improvement", choices=MODES[1:])
    args = parser.parse_args()
    rows = replay()
    groups, residual, issues = audit(rows)
    if args.html:
        build(rows, groups, residual)
    if args.require_improvement and issues[args.require_improvement]:
        raise SystemExit("Hold this variant. Retain the previous route.")
