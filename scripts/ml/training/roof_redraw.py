"""Build the Mooroolbark Vicmap review roster without exposing reference rings."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from . import mooroolbark_vicmap_corpus as vic
from .predict_shadow_eaves import digest, read, write

BASE = Path("docs/mooroolbark-residential")
OUT = BASE / "roof-redraw"
WORK = Path(".run/roof-redraw")
PRIOR = BASE / "eave-personal"
LOCAL = BASE / "eave-choice"


def photo_path(key):
    if key == "adjacent":
        return Path(".run/eave-returns/adjacent/chips")
    location = Path(".run/eave-choice/vicmap/chips") if key == "local" else vic.WORK / "chips"
    return location


def readphoto(r):
    path = photo_path(r["store"]) / (r["id"] + ".png")
    if digest(path) != r["sha256"]:
        raise ValueError("Photo drift " + r["id"])
    return cv2.imread(str(path))


def window(im, bounds):
    # Estimate orientation from photo edges alone. The previous box locates the area of interest.
    a, b, c, d = bounds
    x, y = (a + c) * 0.5, (b + d) * 0.5
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    phi = 0.0
    if lines is not None:
        ls = lines.reshape(-1, 4)
        vec = ls[:, 2:] - ls[:, :2]
        size = np.linalg.norm(vec, axis=1)
        centres = ls[:, :2] + vec * 0.5
        valid = (
            (size >= 9)
            & (abs(centres[:, 0] - x) < (c - a) * 0.54)
            & (abs(centres[:, 1] - y) < (d - b) * 0.54)
        )
        angles = np.arctan2(vec[:, 1], vec[:, 0])
        vote = (np.exp(4j * angles[valid]) * size[valid] ** 1.4).sum()
        if abs(vote) > 5:
            m = np.abs(np.angle(np.exp(4j * angles) / vote)) < 0.48
            phi = np.angle((np.exp(4j * angles[m & valid]) * size[m & valid] ** 1.4).sum()) * 0.25
    side = max(c - a, d - b) * 1.37
    return [round(float(t), 6) for t in (x, y, side, phi)]


def inventory():
    names = {
        q["id"]: q["name"]
        for q in json.loads((PRIOR / "review.js").read_text().split(" = ", 1)[1].rstrip(";\n"))[
            "cases"
        ]
    }
    prev = {q["id"] for q in read(PRIOR / "traces.json")["items"]}
    cases = []
    samples = []
    unresolved = []
    aliases = []
    blocking = []
    a = vic.records(vic.REPORT / "corpus.jsonl")
    refs = {s["id"]: s for s in read(LOCAL / "local-labels.json")}
    for s in read(LOCAL / "local-inputs.json"):
        k = s["id"]
        samples.append(
            dict(
                id=k,
                item=k,
                revision=refs[k]["revision"],
                scope=refs[k]["group"],
                bounds=s["bounds"],
                frame=s["sourceFrame"],
                chipSha256=s["image"]["sha256"],
                tiles=s["tiles"],
                g=s["metresPerPixel"],
                scene=s["scene"],
                rings=[s["eave"]["ring"]],
                split="protected",
                store="local",
            )
        )
    for r in a:
        if r["id"] not in refs:
            samples.append(dict(r, store="corpus"))
    priority = []
    for s in samples:
        key = s["id"]
        tkeys = {tuple(t[:2]) for t in s["tiles"]}
        if s["split"] != "train" or s["scope"] != "unlabelled-address":
            blocking.append((s["frame"], tkeys))
        if not s["rings"]:
            unresolved.append(
                {
                    k: s[k]
                    for k in (
                        "id",
                        "item",
                        "revision",
                        "frame",
                        "bounds",
                        "address",
                        "disposition",
                        "chipSha256",
                    )
                }
            )
            continue
        p = vic.world_shape(s)
        match = max(
            (
                (p.intersection(old).area / p.union(old).area, i)
                for i, old in enumerate(priority)
                if p.intersects(old)
            ),
            default=(0, None),
        )
        if match[0] > 0.52:
            already = cases[match[1]]
            aliases.append(
                dict(
                    id=key,
                    item=s.get("item"),
                    target=already["id"],
                    address=s.get("address"),
                    overlap=round(match[0], 5),
                )
            )
            if s.get("address") and not already.get("address"):
                already["address"] = s["address"]
            continue
        priority.append(p)
        obj = dict(
            id=key,
            item=s.get("item"),
            revision=s.get("revision"),
            address=s.get("address", names.get(key)),
            frame=s["frame"],
            scene=s["scene"],
            scope=s["scope"],
            bounds=s["bounds"],
            sha256=s["chipSha256"],
            store=s["store"],
            g=s["g"],
            split=s["split"],
            tiles=s["tiles"],
            disposition=s.get("disposition"),
            prior=key in prev,
        )
        im = readphoto(obj)
        # Search rectangle only. Never use a prior vertex as an annotation.
        local = tuple(np.array(p.bounds) - np.tile(s["bounds"][:2], 2))
        obj["window"] = window(im, local)
        obj["size"] = list(im.shape[:2][::-1])
        cases.append(obj)
    locked = {t for _, ts in blocking for t in ts}
    frames = {f for f, _ in blocking}
    for s in cases:
        s["eligiblePool"] = bool(
            s["scope"] == "unlabelled-address"
            and s["split"] == "train"
            and s["frame"] not in frames
            and not locked.intersection(tuple(t[:2]) for t in s["tiles"])
        )
    cases.sort(key=lambda s: (s["prior"], not s["eligiblePool"], s["scope"], s["id"]))
    for i, r in enumerate(cases, 1):
        r["n"] = i
    write(OUT / "roster.json", dict(cases=cases, aliases=aliases, unresolved=unresolved))
    print(
        len(cases),
        len(aliases),
        len(unresolved),
        Counter((s["eligiblePool"], s["scope"], s["prior"]) for s in cases),
    )
    print([(q["id"], q["target"]) for q in aliases])


def extend():
    # Larger native frames for source context. Keep every exact input and geotransform.
    archive = vic.Archive()
    manifest = read(OUT / "roster.json")
    for r in manifest["cases"]:
        x, y, d, t = r["window"]
        w, h = r["size"]
        if r["scope"] == "unlabelled-address":
            d = max(253, d * 1.44)
            # These two unit searches need the full length of the connected roof.
            if r["id"] in {"pfi-202063322", "pfi-202063823"}:
                side = 1200 if r["id"] == "pfi-202063322" else 520
                shift = 315 if side == 1200 else 92
                x -= np.sin(t) * shift
                y += np.cos(t) * shift
                d = side
        edge = d * (abs(np.sin(t)) + abs(np.cos(t))) * 0.5
        pad = max(0, int(np.ceil(edge - min(x, y, w - x, h - y)))) + 20
        if r["n"] in (138, 193, 197, 215, 211, 212, 213, 232, 176, 178):
            d *= 2.1 if r["n"] != 232 else 3.5
            pad = 700 if r["n"] == 232 else 390
        uid = str(r["n"])
        bigger = dict(
            id=uid, bounds=(np.array(r["bounds"]) + np.array([-1, -1, 1, 1]) * pad).tolist()
        )
        if not archive.chip(bigger, workspace=WORK):
            raise ValueError(uid)
        pic = cv2.imread(str(WORK / "chips" / (uid + ".png")))
        if not np.array_equal(pic[pad : pad + h, pad : pad + w], readphoto(r)):
            raise ValueError("Misregistration")
        r["context"] = bigger
        r["display"] = [x + pad, y + pad, d, t]
    archive.workers.shutdown()
    write(OUT / "frames.json", manifest)


# Offline proposals only. Never write to a human annotation or export a positive by default.
DATA = Path("data/reviews/eyes/roof-redraw-2026-12-12")
RISKS = dict(
    a="attachment or roof level",
    u="shared extent",
    t="canopy",
    s="shadow",
    b="low detail",
    f="crop",
)
CONF = {"l": "low", "m": "medium", "h": "high"}


def normalized(code):
    tag, *vertices = code.split()
    if not vertices:
        return []
    assert len(vertices) >= 2 and all(len(v) == 4 and v.isdigit() for v in vertices)
    v = [[int(p[:2]), int(p[2:])] for p in vertices]
    if len(v) == 2:
        (x, y), (a, b) = v
        v = [[x, y], [a, y], [a, b], [x, b]]
    return np.array(v, dtype=float)


def unproject(code, window, zoom=1):
    x, y, d, t = window
    c, q = np.cos(t), np.sin(t)
    R = np.array([[c, q], [-q, c]])
    return ((normalized(code) - 50) @ R * d * zoom / 100 + [x, y]).round(3).tolist()


def extra(manifest, codes):
    import csv

    with (BASE / "address-results.csv").open() as f:
        addr = {"pfi-" + q["vicmap_address_pfi"]: q for q in csv.DictReader(f)}
    corpus = {q["id"]: q for q in vic.records(vic.REPORT / "corpus.jsonl")}
    for i, r in enumerate(manifest["unresolved"], 319):
        q = corpus[r["id"]]
        e = addr[r["id"]]
        bounds = q["bounds"]
        size = np.subtract(bounds[2:], bounds[:2])
        phrases = codes["additional"].get(str(i), [])
        s = dict(
            n=i,
            store="corpus",
            id=r["id"],
            scope="site",
            sha256=r["chipSha256"],
            scene=q["scene"],
            frame=q["frame"],
            size=size.tolist(),
            bounds=bounds,
            tiles=q["tiles"],
            g=q["g"],
            address=q["address"],
            item=q["item"],
            revision=q["revision"],
            eligiblePool=False,
            split="protected",
            reason=e["review_evidence"],
            category=e["type"],
        )
        view = [*size * 0.5, max(size), 0]
        yield s, [(p.split()[0], unproject(p, view)) for p in phrases]
    labs = read(BASE / "eave-returns/adjacent-labels.json")
    for i, q in enumerate(read(BASE / "eave-returns/adjacent-inputs.json"), 338):
        ext = codes["adjacent"][i - 338]
        size = np.subtract(q["bounds"][2:], q["bounds"][:2])
        r = dict(
            n=i,
            id=q["id"],
            item=q["id"],
            revision=next(z["revision"] for z in labs if z["id"] == q["id"]),
            address=None,
            scope="adjacent",
            store="adjacent",
            sha256=q["image"]["sha256"],
            frame=q["sourceFrame"],
            scene=q["scene"],
            tiles=q["tiles"],
            bounds=q["bounds"],
            g=q["metresPerPixel"],
            size=size.tolist(),
            split="protected",
            eligiblePool=False,
        )
        yield r, [(ext["tag"], ext["ring"])]


def placements(manifest, codes):
    prev = {s["id"]: s for s in read(PRIOR / "traces.json")["items"]}
    assert set(codes["codes"]) == {str(s["n"]) for s in manifest["cases"] if not s["prior"]}
    for r in manifest["cases"]:
        n = r["n"]
        if r["prior"]:
            p = prev[r["id"]]
            assert p["sha256"] == r["sha256"]
            r["reason"] = p["evidence"] + " " + p["limit"]
            r["priorEdges"] = p["edgeReview"]
            t = "ma" if p["edgeReview"].count("unresolved") / len(p["ring"]) < 0.5 else "la"
            yield r, [(t, p["ring"])]
            continue
        s = codes["codes"][str(n)]
        if " " not in s:
            r["category"] = s
            r["reason"] = {
                "frame": "Visible frame without a finished roof surface.",
                "construction": "Construction or clearance on the archived aerial.",
                "same-76": "Same connected cover as 76. Partial view kept for audit.",
            }[s]
            yield r, []
            continue
        d = unproject(s, r["display"], 1.85 if n in codes["zoom"] else 1)
        offset = np.subtract(r["bounds"][:2], r["context"]["bounds"][:2])
        yield r, [(s.split()[0], (np.array(d) - offset).round(3).tolist())]
    yield from extra(manifest, codes)


def source(r, context=False):
    if context and "context" in r:
        path = WORK / "chips" / (r["context"]["id"] + ".png")
        if digest(path) != r["context"]["chipSha256"]:
            raise ValueError(r["id"])
        return cv2.imread(str(path)), np.subtract(r["bounds"][:2], r["context"]["bounds"][:2])
    return readphoto(r), np.zeros(2)


def complete_square(ring, edge, start, end, depth):
    """Complete one obscured corner from two side bearings on a reviewed eave.

    Offsets are native pixels measured along the eave. Only use a square when
    the observed depth on the clear side agrees within one source pixel.
    """
    p = np.array(ring, dtype=float)
    roof = Polygon(p)
    if not roof.is_valid or not 0 <= edge < len(p):
        raise ValueError("Invalid source eave")
    a, b = p[edge], p[(edge + 1) % len(p)]
    length = np.linalg.norm(b - a)
    if not (0 < start < end < length and depth > 0 and abs(end - start - depth) <= 1):
        raise ValueError("Inconsistent square evidence")
    u = (b - a) / length
    normal = np.array([u[1], -u[0]]) * (1 if roof.exterior.is_ccw else -1)
    left, right = a + start * u, a + end * u
    shift = normal * (end - start)
    corners = np.array([left, left + shift, right + shift, right])
    result = np.vstack([p[: edge + 1], corners, p[edge + 1 :]])
    poly = Polygon(result)
    if not poly.is_valid or not np.isclose(poly.area - roof.area, (end - start) ** 2):
        raise ValueError("Square overlaps another roof return")
    return result.round(4).tolist()


def bridge_returns(ring, start, end, *, continuous_cover=False):
    """Only join reviewed returns with independent evidence of a continuous cover.

    The two outer feet set the direction. Only their adjacent *outer* tips
    supply depth, so a previously inferred corner inside the gap has no vote.
    """
    p = np.asarray(ring, float)
    if continuous_cover is not True:
        raise ValueError("Aligned tips alone do not establish a continuous cover")
    if not 0 <= start < start + 5 < end < len(p):
        raise ValueError("Two outer returns required")
    a, b = p[start], p[end]
    along = b - a
    if not np.linalg.norm(along):
        raise ValueError("Coincident supports")
    along /= np.linalg.norm(along)
    out = np.array([along[1], -along[0]]) * (1 if Polygon(p).exterior.is_ccw else -1)
    tips = p[[start + 1, end - 1]] - a
    heights = tips @ out
    if heights.min() <= 0 or np.ptp(heights) > 2:
        raise ValueError("Returns do not share a rear eave within two pixels")
    reach = tips @ along
    left = a + min(0, reach[0]) * along
    right = a + max(np.linalg.norm(b - a), reach[1]) * along
    shift = heights.max() * out
    rectangle = [left, left + shift, right + shift, right]
    result = np.vstack([p[:start], rectangle, p[end + 1 :]])
    if not Polygon(result).is_valid or not Polygon(result).buffer(1).covers(Polygon(p)):
        raise ValueError("Joined outline clips an existing return")
    return result.round(4).tolist()


def square_eave_corner(ring, corner):
    """Project the preceding corner onto the following eave to replace a clipped tip."""
    p = np.array(ring, float)
    anchor, tip, base = p[corner - 1], p[corner], p[(corner + 1) % len(p)]
    v = tip - base
    if not v @ v or (anchor - base) @ v <= v @ v:
        raise ValueError("Corner would shorten the visible eave")
    p[corner] = base + v * (((anchor - base) @ v) / (v @ v))
    if not Polygon(p).is_valid or not Polygon(p).buffer(1e-6).covers(Polygon(ring)):
        raise ValueError("Corner would cut into the roof")
    return p.round(4).tolist()


def label(r, tag, pts, im, origin):
    pts = np.array(pts, float)
    shape = Polygon(pts)
    pix = pts + origin
    if (
        not shape.is_valid
        or not shape.area
        or (pix < 0).any()
        or (pix > im.shape[1::-1]).any()
        or len(set(map(tuple, pts))) != len(pts)
    ):
        raise ValueError((r["n"], "invalid perimeter", pts.tolist()))
    edges = []
    for i, (a, b) in enumerate(zip(pix, np.roll(pix, -1, axis=0), strict=True)):
        v = b - a
        dist = np.linalg.norm(v)
        normal = np.array([-v[1], v[0]]) / dist
        coords = (
            a + v * np.linspace(0.12, 0.88, 27)[:, None, None] + normal * np.array([-2, 2])[:, None]
        )
        colors = cv2.remap(
            im, coords.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        contrast = np.linalg.norm(colors[:, 0].astype(float) - colors[:, 1], axis=1)
        support = float(np.mean(contrast >= 30))
        grade = tag[0]
        if (
            support < 0.33
            or dist * r["g"] < 1.25
            or (r.get("priorEdges") and r["priorEdges"][i] == "unresolved")
        ):
            grade = "l"
        elif support < 0.60 and grade == "h":
            grade = "m"
        edges.append(
            dict(
                start=i,
                metres=round(float(dist * r["g"]), 3),
                support=round(support, 3),
                confidence=CONF[grade],
            )
        )
    return dict(
        ring=pts.tolist(),
        holes=[],
        confidence=CONF[tag[0]],
        risks=[RISKS[c] for c in tag[1:]],
        edges=edges,
    )


def snapshot():
    manifest = read(OUT / "frames.json")
    codes = read(DATA / "placements.json")
    rows = []
    polys = []
    for r, parts in placements(manifest, codes):
        im, origin = source(r, True)
        labels = [label(r, t, p, im, origin) for t, p in parts]
        for lab in labels:
            z = Polygon(np.array(lab["ring"]) + r["bounds"][:2])
            for n, u in polys:
                if u.intersects(z) and u.intersection(z).area / min(u.area, z.area) > 0.32:
                    print(
                        "check shared area",
                        n,
                        r["n"],
                        round(u.intersection(z).area / min(u.area, z.area), 3),
                    )
            polys.append((r["n"], z))
        row = {
            k: r[k]
            for k in (
                "id",
                "n",
                "item",
                "revision",
                "scene",
                "frame",
                "scope",
                "bounds",
                "sha256",
                "size",
                "store",
                "g",
                "split",
                "address",
                "eligiblePool",
                "tiles",
                "context",
                "reason",
                "category",
                "prior",
            )
            if k in r
        }
        row.update(
            provenance="assistant-vicmap",
            humanReviewed=False,
            trainingEligible=False,
            reviewOnly=True,
            annotations=labels,
        )
        rows.append(row)
    info = dict(
        source="Archived Vicmap z20",
        coordinates="Open rings in original chip pixels, x right and y down. For context pixels add bounds origin minus context origin.",
        confidence="Visual ordinal estimate. Edge confidence is capped by native contrast, length and unresolved review notes.",
        placements=digest(DATA / "placements.json"),
        frames=digest(OUT / "frames.json"),
        aliases=manifest["aliases"],
        cases=rows,
    )
    write(DATA / "annotations.json", info)
    print(len(rows), len(polys), Counter(a["confidence"] for r in rows for a in r["annotations"]))


def restore_chips():
    """Rehydrate the exact reviewed files from the archive without moving any vertices."""
    archive = vic.Archive()
    try:
        for record in read(OUT / "current.json")["cases"]:
            root = photo_path(record["store"]).parent
            for frame, workspace in [
                (dict(id=record["id"], bounds=record["bounds"], chipSha256=record["sha256"]), root),
                (record.get("context"), WORK),
            ]:
                if not frame:
                    continue
                path = workspace / "chips" / (frame["id"] + ".png")
                if not path.exists():
                    if not archive.chip(dict(frame), workspace=workspace):
                        raise FileNotFoundError(path)
                if digest(path) != frame["chipSha256"]:
                    raise ValueError("Different archived photo " + str(path))
    finally:
        archive.workers.shutdown()


if __name__ == "__main__":
    restore_chips()
