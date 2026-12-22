"""An offline eave-offset ranker trained on isolated Vicmap assistant traces only."""

import hashlib
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from shapely.geometry import Polygon

from .roof_redraw import BASE, LOCAL, OUT, WORK, digest, read, source, vic, write

# Replay the sealed snapshot. Live Fieldwork changes must never enter this experiment.
DATA = OUT

OFF = np.arange(-8, 9, dtype=float)
WEIGHTS = {"high": 1.0, "medium": 0.4, "low": 0.0}


def tiles(r):
    return {tuple(t[:2]) for t in r.get("context", r)["tiles"]}


def partition(rows):
    # Hold out both the original split and the wider chips, including duplicate views.
    blocked = [r for r in rows if not r["eligiblePool"]]
    frozen = [
        s
        for s in vic.records(vic.REPORT / "corpus.jsonl")
        if s["scope"] != "unlabelled-address" or s["split"] != "train"
    ]
    frames = {r["frame"] for r in blocked + frozen}
    locked = set().union(*(tiles(r) for r in blocked + frozen))
    ans = {}
    for r in rows:
        k = r["id"]
        if not r["eligiblePool"]:
            reason = "evaluation" if r["annotations"] and r["scope"] != "site" else "review"
        elif (
            r["scope"] != "unlabelled-address"
            or r["split"] != "train"
            or r["frame"] in frames
            or tiles(r) & locked
        ):
            reason = "shared imagery"
        elif len(r["annotations"]) != 1:
            reason = "review"
        else:
            a = r["annotations"][0]
            reason = (
                "fit"
                if a["confidence"] != "low" and "shared extent" not in a["risks"]
                else "review"
            )
        ans[k] = reason
    if len(ans) != len(rows):
        raise ValueError("duplicate roof id")
    return ans


def edges(ring):
    p = np.asarray(ring, dtype=float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    flip = not Polygon(p).exterior.is_ccw
    for i, (a, b) in enumerate(zip(p, np.roll(p, -1, axis=0), strict=True)):
        if flip:
            a, b = b, a
        dist = np.linalg.norm(b - a)
        if dist > 0:
            v = (b - a) / dist
            yield i, a, b, np.array([-v[1], v[0]]), dist


def profile(im, a, b, n):
    # Every offset samples the same along-eave positions. No prior outline score or ID.
    pts = a + (b - a) * np.linspace(0.09, 0.91, 39)[:, None]
    xy = pts + np.arange(-16, 17)[:, None, None] * n
    if (xy < 0).any() or (xy >= np.array(im.shape[1::-1]) - 1).any():
        return None
    rgb = cv2.remap(im, xy.astype(np.float32), None, cv2.INTER_LINEAR).astype(float) / 255
    at = np.arange(8, 25)
    features = []

    def stats(values):
        features.extend((values.mean(1), values.std(1), np.quantile(values, 0.25, axis=1)))

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    for d in (1, 2, 4, 7):
        left, right = rgb[at - d], rgb[at + d]
        diff = norm(right - left)
        stats(diff)
        if d == 2:
            contrast = diff.mean(1)
        stats(norm(right - right.mean(2, keepdims=True) - left + left.mean(2, keepdims=True)))
        features.append((diff > 0.14).mean(1))
        features.append(norm((right - left).mean(1)))
    for s in (-1, 1):
        v = rgb[at + 4 * s]
        stats(v.mean(2))
        stats(2 * v[:, :, 1] - v[:, :, 0] - v[:, :, 2])
        stats(norm(v - rgb[at + 7 * s]))
        stats(norm(v - rgb[at + s]))
    return np.stack(features, axis=1), contrast


def scores(model, x):
    return ((x - np.array(model["centre"])) / np.array(model["spread"])) @ model["coef"]


def train(rows, roles, folder, *, allowed_edges=None):
    x = []
    weights = []
    used = {}
    for r in rows:
        if roles[r["id"]] != "fit":
            continue
        if (
            not r["eligiblePool"]
            or r["split"] != "train"
            or r["scope"] != "unlabelled-address"
            or r["store"] != "corpus"
            or r.get("referenceSeen")
            or r.get("humanReviewed")
            or r.get("provenance") != "assistant-vicmap"
            or len(r["annotations"]) != 1
            or r["annotations"][0]["confidence"] == "low"
            or "shared extent" in r["annotations"][0]["risks"]
        ):
            raise ValueError("Protected source")
        im, _ = source(r)
        ann = r["annotations"][0]
        selected = []
        for i, a, b, n, d in edges(ann["ring"]):
            if allowed_edges is not None and i not in allowed_edges[r["id"]]:
                continue
            w = WEIGHTS[ann["edges"][i]["confidence"]]
            if not w or d * r["g"] < 1.8:
                continue
            feat = profile(im, a, b, n)
            if feat is None:
                continue
            selected.append(dict(edge=i, weight=w))
            x.append(feat[0])
            weights.append(w)
        if selected:
            used[r["id"]] = selected
        else:
            roles[r["id"]] = "review"
    if len(used) < 10:
        raise ValueError("Insufficient independent labels")
    x = np.stack(x)
    w = np.asarray(weights)
    w /= w.sum()
    centre = x.mean((0, 1))
    spread = x.std((0, 1)).clip(0.025)
    x = (x - centre) / spread
    # Soft labels tolerate roughly one native pixel of placement uncertainty.
    y = np.exp(-0.5 * (OFF / 1.25) ** 2)
    y /= y.sum()

    def fun(beta):
        s = x @ beta
        z = s - logsumexp(s, axis=1, keepdims=True)
        loss = -w @ (z @ y) + 0.04 * (beta @ beta)
        grad = np.einsum("i,ij,ijk->k", w, np.exp(z) - y, x) + 0.08 * beta
        return loss, grad

    opt = minimize(fun, np.zeros(x.shape[-1]), method="L-BFGS-B", jac=True)
    if not opt.success:
        raise ValueError(opt.message)
    m = dict(
        type="vicmap-eave-offset-v1",
        reviewOnly=True,
        labels=digest(DATA / "annotations.json"),
        used=used,
        centre=centre.tolist(),
        spread=spread.tolist(),
        coef=opt.x.tolist(),
        offsetPixels=OFF.tolist(),
    )
    if folder != OUT:
        m["detail"] = digest(DATA / "detail.json")
    write(folder / "ranker.json", m)
    write(folder / "roles.json", roles)
    print("fit", len(used), len(x), Counter(roles.values()))
    return m


def recover(im, ring, g, key, m):
    out = []
    for i, a, b, n, d in edges(ring):
        if d * g < 1.8:
            continue
        seed = hashlib.sha256((key + "|" + str(i)).encode()).digest()
        shift = (1 if seed[0] % 2 else -1) * (3 + seed[1] % 4)
        f = profile(im, a + n * shift, b + n * shift, n)
        if f is None:
            continue
        x, strength = f
        out.append(
            dict(
                edge=i,
                baseline=abs(shift) * g,
                contrast=abs(shift + float(OFF[strength.argmax()])) * g,
                ranker=abs(shift + float(OFF[scores(m, x).argmax()])) * g,
            )
        )
    return out


def proposed_offset(im, a, b, n, m):
    """Keep the same search and acceptance rule for calibration and replay."""
    feat = profile(im, a, b, n)
    if feat is None:
        return None
    s = scores(m, feat[0])
    k = np.argmax(s - 0.09 * OFF**2)
    if abs(OFF[k]) > 3 or s[k] - s[8] < 1.15:
        return None
    return k


def trial(im, ring, g, m, *, approve=None):
    # A deliberately cautious replay on the existing drawing. Never change topology.
    p = np.asarray(ring, float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    moved = p.copy()
    occupied = set()
    for i, a, b, n, d in edges(p):
        j = (i + 1) % len(p)
        if i in occupied or j in occupied or d * g < 3:
            continue
        k = proposed_offset(im, a, b, n, m)
        if k is None:
            continue
        if approve is not None and not approve(im, a, b, n, m, k):
            continue
        test = moved.copy()
        test[[i, j]] += n * OFF[k]
        shape = Polygon(test)
        if shape.is_valid and abs(shape.area / Polygon(p).area - 1) < 0.05:
            moved = test
            occupied.update((i, j))
    return Polygon(moved)


def run(detail=False):
    rows = read(DATA / "annotations.json")["cases"]
    roles = partition(rows)
    folder = OUT
    if detail:
        folder = OUT / "detail"
        for raw in read(DATA / "detail.json").values():
            r = rows[raw["n"] - 1]
            if raw["id"] != r["id"] or r["sha256"] != raw["sourceSha256"] or raw["referenceSeen"]:
                raise ValueError("Mixed images or reviewed targets")
            if r["scope"] == "site":
                continue
            if roles[r["id"]] != "fit":
                raise ValueError("Protected target")
            r["annotations"] = raw["annotations"]
        roles = partition(rows)
    train(rows, roles, folder)
    return rows, roles, read(folder / "ranker.json"), folder


def outline_metrics(truth, p):
    return dict(iou=truth.intersection(p).area / truth.union(p).area)


def include_controls(rows):
    # One accepted record views a second extent of an edited roof. Replay all
    # control inputs, but never create another training example from that crop.
    views = {s["id"]: s for s in read(LOCAL / "local-inputs.json")}
    existing = {r["id"]: r for r in rows}
    labels = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    result = list(rows)
    for alias in read(DATA / "annotations.json")["aliases"]:
        k = alias["id"]
        if k not in views:
            continue
        s = views[k]
        target = existing[alias["target"]]
        result.append(
            dict(
                id=k,
                n=target["n"],
                store="local",
                sha256=s["image"]["sha256"],
                scope=labels[k]["group"],
                revision=labels[k]["revision"],
                g=s["metresPerPixel"],
                annotations=[],
            )
        )
    if set(views) - {v["id"] for v in result}:
        raise ValueError("missing evaluation views")
    return result


def evaluate(rows, roles, model, folder):
    rows = include_controls(rows)
    audit = {}
    raw = read(DRAWINGS)
    if model["labels"] != digest(DATA / "annotations.json"):
        raise ValueError("stale weights")
    # No access to held-out vertices before predictions are written.
    for r in rows:
        if r["scope"] not in ("edited", "accepted", "adjacent"):
            continue
        after = raw[r["id"]]["after"]
        if after.get("holes"):
            audit[r["id"]] = after["ring"]
            continue
        im, _ = source(r)
        audit[r["id"]] = list(trial(im, after["ring"], r["g"], model).exterior.coords)[:-1]
    write(WORK / ("candidate.json" if folder == OUT else "candidate-detail.json"), audit)
    byid = {
        r["id"]: r
        for r in (
            read(LOCAL / "local-labels.json") + read(BASE / "eave-returns/adjacent-labels.json")
        )
    }
    bench = []
    tests = []
    for r in rows:
        k = r["id"]
        if k in byid:
            q = byid[k]
            if q["photo"] != r["sha256"] or q["revision"] != r["revision"]:
                raise ValueError("stale reference")
            truth = Polygon(q["ring"], q.get("holes", []))
            holes = raw[k]["after"].get("holes", [])
            before = Polygon(raw[k]["after"]["ring"], holes)
            after = Polygon(audit[k], holes)
            a = r["annotations"]
            item = dict(
                id=k,
                n=r["n"],
                scope=r["scope"],
                model=outline_metrics(truth, before)["iou"],
                trial=outline_metrics(truth, after)["iou"],
                changed=not before.equals(after),
            )
            if a:
                p = Polygon(a[0]["ring"])
                item.update(confidence=a[0]["confidence"], visual=outline_metrics(truth, p)["iou"])
            bench.append(item)
            if r["scope"] == "edited":
                im, _ = source(r)
                tests.extend(
                    dict(group="saved edits", id=k, **z)
                    for z in recover(im, q["ring"], r["g"], k, model)
                )
        elif roles[k] == "evaluation" and r["scope"] == "unlabelled-address":
            im, _ = source(r)
            tests.extend(
                dict(group="held out assistant", id=k, **z)
                for z in recover(im, r["annotations"][0]["ring"], r["g"], k, model)
            )
    write(folder / "per-roof.json", bench)
    write(folder / "per-edge.json", tests)
    groups = {}
    for name in ("edited", "accepted", "adjacent"):
        g = [v for v in bench if v["scope"] == name]
        pairs = [v for v in g if "visual" in v]
        delta = np.array([v["trial"] - v["model"] for v in g])
        groups[name] = dict(
            count=len(g),
            paired=len(pairs),
            changed=sum(v["changed"] for v in g),
            better=int(sum(delta > 1e-7)),
            worse=int(sum(delta < -1e-7)),
            delta=float(delta.mean()),
            original=float(np.mean([v["model"] for v in g])),
            trial=float(np.mean([v["trial"] for v in g])),
            pairedModel=float(np.mean([v["model"] for v in pairs])),
            visual=float(np.mean([v["visual"] for v in pairs])),
        )
    totals = {}
    for name in ("saved edits", "held out assistant"):
        g = [v for v in tests if v["group"] == name]
        totals[name] = dict(n=len(g), roofs=len({v["id"] for v in g}))
        for key in ("baseline", "contrast", "ranker"):
            errors = np.array([v[key] for v in g])
            totals[name][key] = dict(mae=float(errors.mean()), within25=int(sum(errors <= 0.25)))
    calibration = {}
    for grade in WEIGHTS:
        g = [v["visual"] for v in bench if v["scope"] == "edited" and v.get("confidence") == grade]
        calibration[grade] = dict(
            count=len(g), mean=float(np.mean(g)), above85=sum(x >= 0.85 for x in g)
        )
    report = dict(
        groups=groups,
        localisation=totals,
        confidenceOnEdits=calibration,
        roles=dict(Counter(roles.values())),
        usedEdges=sum(map(len, model["used"].values())),
        drawingSource=digest(DRAWINGS),
        ranker=digest(folder / "ranker.json"),
    )
    write(folder / "results.json", report)
    print(report)


DRAWINGS = WORK.parent / "eave-steps" / "local-drawings.json"

if __name__ == "__main__":
    evaluate(*run())
    evaluate(*run(True))
