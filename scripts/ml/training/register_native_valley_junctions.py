"""Register blind native model output by its source image and eave; optionally infer another chip."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .. import registered_valley_junctions as registration
from ..intersecting_pitch_evidence import corners, units
from ..scene_training import atomic_text
from . import mooroolbark_vicmap_corpus as corpus
from .small_eave_returns import digest, read

SOURCE = Path("docs/mooroolbark-residential/vicmap-valley-conflicts")


def junctions(pred, row):
    from shapely.affinity import scale

    g = row["g"]
    roof = Polygon(row["rings"][0], row["rings"][1:])
    vertex, _, mask, _ = corners(scale(roof, xfact=g, yfact=g, origin=(0, 0)))
    notches = vertex[mask]
    if not len(notches):
        return []
    scene = read(Path("data/scenes") / row["scene"] / "latest.json")
    if scene["image_sha256"] != row["frame"] or pred["chip"] != row["chipSha256"]:
        return []
    chip = corpus.WORK / "chips" / (row["id"] + ".png")
    if not chip.is_file() or digest(chip) != pred["chip"]:
        return []
    basis = corpus.world([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], scene) - np.array(row["bounds"][:2])
    inverse = np.linalg.inv(basis[1:] - basis[0])

    def px(coords):
        return ((np.asarray(coords) - basis[0]) @ inverse).round(6).tolist()

    explicit = {
        json.dumps(e["valley"]["points"]): e["crossAfter"]
        for e in pred.get("edits", [])
        if e["action"] == "valley ends" and e["crossAfter"]["kind"] == "ridge"
    }
    ridges = [q for q in pred["lines"] if q["kind"] == "ridge"]
    output = []
    for q in pred["lines"]:
        if q["kind"] != "valley" or q.get("source") == "inherited":
            continue
        p = np.asarray(q["points"])
        crest = explicit.get(json.dumps(q["points"]))
        kind = "resolved crossing"
        if crest is None:
            kind = "native ridge junction"
            # Measure a transverse roof crest and a re-entrant eave at opposite ends.
            i = int(np.argmin(np.linalg.norm(p[:, None] * g - notches, axis=2).min(1)))
            if np.linalg.norm(p[i] * g - notches, axis=1).min() > 1.35:
                continue
            tip = Point(p[1 - i])
            candidates = [
                r
                for r in ridges
                if abs(units(np.subtract(*r["points"])) @ units(p[1] - p[0])) < 0.90
            ]
            crest = min(
                candidates, key=lambda r: LineString(r["points"]).distance(tip), default=None
            )
            if crest is None or LineString(crest["points"]).distance(tip) * g > 2 * g:
                continue
        output.append(
            dict(
                points=px(p),
                crest=px(crest["points"]),
                score=q["score"],
                type=kind,
                chip=pred["chip"],
            )
        )
    return (
        [dict(ring=px(row["rings"][0]), holes=[px(r) for r in row["rings"][1:]], junctions=output)]
        if output
        else []
    )


def build(extra=()):
    rows = {r["id"]: r for r in corpus.records(corpus.REPORT / "corpus.jsonl")}
    ledger = SOURCE / "span-drawings.jsonl"
    if digest(ledger) != read(SOURCE / "span-seal.json")["drawings"]:
        raise ValueError("The frozen native drawings changed")
    drawings = {
        r["id"]: r for r in corpus.records(ledger) if r["arm"] == "guarded" and r["id"] in rows
    }
    if extra:
        from .guard_vicmap_valley_span import predict

        for uid in extra:
            drawings[uid] = predict(uid)
    frames = {}
    for uid, pred in drawings.items():
        row = rows[uid]
        witnesses = junctions(pred, row)
        if witnesses:
            frames.setdefault(row["frame"], []).extend(witnesses)
    raw = json.dumps(frames, sort_keys=True, separators=(",", ":")).encode()
    atomic_text(
        registration.INDEX,
        json.dumps(
            dict(
                sourceModel=digest(SOURCE / "span-policy.json"),
                sourceDrawings=digest(ledger),
                geometrySha256=hashlib.sha256(raw).hexdigest(),
                frames=frames,
            ),
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    print(
        "Registered independently predicted junctions",
        sum(len(z["junctions"]) for a in frames.values() for z in a),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--infer-id", action="append", default=[])
    build(p.parse_args().infer_id)
