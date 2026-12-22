"""Evaluate fixed predictions against independent review marks and planted discrepancies."""

import hashlib
from collections import Counter

import cv2
import numpy as np
from shapely import Polygon, from_wkt
from shapely.affinity import translate

from . import check_photo_alignment as audit

OUT = audit.OUT
G = audit.G
SOURCE = OUT / "visual-checks.json"


def measure(rgb, p, target, check=None):
    if check is None:
        check = audit.optical.assess(rgb, p, G)
    q = Polygon(check["proposal"]) if check["proposal"] is not None else p

    def metrics(poly):
        return dict(
            error=round(float(poly.hausdorff_distance(target) * G), 4),
            overlap=round(float(poly.intersection(target).area / poly.union(target).area), 5),
        )

    return dict(
        status=check["status"], reason=check["reason"], before=metrics(p), after=metrics(q)
    )


def probes(rgb, p):
    test = [dict(kind="clean", **measure(rgb, p, p))]
    for i, (x, y) in enumerate([(1, 0), (0, 1), (-1, 0), (0, -1)]):
        t = translate(p, x * 1.5 / G, y * 1.5 / G)
        test.append(dict(kind="shift", index=i, **measure(rgb, t, p)))
        edge = np.asarray(p.exterior.coords)[:-1].copy()
        j = (i + 1) % 4
        d = edge[j] - edge[i]
        n = d[::-1] * [1, -1] / np.linalg.norm(d)
        if not p.exterior.is_ccw:
            n = -n
        edge[[i, j]] += n / G
        test.append(dict(kind="side", index=i, **measure(rgb, Polygon(edge), p)))
    return test


def summary(rows):
    return dict(
        trials=len(rows),
        statuses=Counter(q["status"] for q in rows),
        flagged=sum(q["status"] != "supported" for q in rows),
        suggested=sum(q["status"] in ("offset", "edge_fit") for q in rows),
        within35cm=sum(q["after"]["error"] <= 0.35 for q in rows),
        improved=sum(q["after"]["error"] < q["before"]["error"] for q in rows),
        worse=sum(q["after"]["error"] > q["before"]["error"] for q in rows),
        meanBefore=round(float(np.mean([q["before"]["error"] for q in rows])), 4),
        meanAfter=round(float(np.mean([q["after"]["error"] for q in rows])), 4),
    )


def test():
    controls = {row["uid"]: row for row, s, *_ in audit.rows() if s["kind"] == "intact"}
    photos = audit.frozen.data.CHIPS
    results = []
    for r in audit.read(SOURCE):
        control = controls[r["uid"]]
        rgb = cv2.imread(str(photos / (r["uid"] + ".png")))[:, :, ::-1].copy()
        if not control["sha"] == r["sha"] == hashlib.sha256(rgb.tobytes()).hexdigest():
            raise ValueError("Different photo")
        q = control["input"]
        item = dict(uid=r["uid"], number=r["number"], status=q["status"], tests=[])
        if r["points"]:
            p = Polygon(r["points"])
            if not p.is_valid:
                raise ValueError("Invalid visual trace")
            item["tests"] = probes(rgb, p)
            src = audit.read(audit.ROOT / (r["tile"] + "-inputs.json"))
            orig = from_wkt(next(o["p"] for o in src["items"] if o["uid"] == r["uid"]))
            item["source"] = measure(rgb, orig, p, q)
        results.append(item)
    groups = {
        k: summary([q for row in results for q in row["tests"] if q["kind"] == k])
        for k in ("clean", "shift", "side")
    }
    groups["source"] = summary([row["source"] for row in results if "source" in row])
    detail = dict(
        marks=audit.digest(SOURCE),
        predictions=audit.digest(OUT / "locked.json"),
        groups=groups,
        results=results,
    )
    audit.save(OUT / "challenge.json", detail)
    for k, v in groups.items():
        print(k, v)
    for r in results:
        q = r.get("source")
        print(
            r["number"],
            r["status"],
            q["before"]["error"] if q else "-",
            q["after"]["error"] if q else "-",
        )


if __name__ == "__main__":
    test()
