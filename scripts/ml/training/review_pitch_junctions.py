"""Seal drawings from the production entry point and grade independent Mooroolbark edits."""

import argparse
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon

from .. import evaluate_valleys as signed
from .. import pitch_junction_evidence as evidence
from .. import roof_line_field as field
from .. import scene_roof_network as scene_net
from ..query_roof_line_field import trace
from ..query_small_eaves import blind
from ..roof_skeleton_events import bounded_solver
from . import bench_roof_line_field as bench
from .pitch_junction_data import OUT, WORK
from .report_shadow_valleys import board
from .small_eave_returns import digest, read, write
from .valley_span_metrics import measure

LOCAL = WORK / "mooroolbark-verified.json"
LONG_ROOF = "4fa078ff5ac6a8d4"


def previous():
    file = bench.WORK / "mooroolbark-after.json"
    assert digest(file) == read(bench.OUT / "mooroolbark-seal.json")["predictions"]
    return read(file)


def draw():
    old = previous()
    assert digest(bench.LOCAL) == read(bench.SHADOW / "mooroolbark-after-seal.json")["choices"]
    base = read(bench.LOCAL)
    out = {}
    for r in read(signed.HUMANS)["cases"]:
        uid = r["modelObject"]
        directory = Path("data/scenes") / r["scene"]
        scene = read(directory / "latest.json")
        original = base[uid]
        assert (
            scene["model_signature"] == r["signature"]
            and scene["image_sha256"] == old[uid]["source"] == original["source"]
        )
        photo = scene_net.read_source(directory, scene)
        obj = next(o for o in scene["objects"] if o["id"] == uid)
        shape = original["outline"] or original["eave"]
        roof = Polygon(shape["ring"], shape.get("holes") or [])
        optics = {}
        g = scene_net.grid(scene)[1]
        if original["eave"].get("zoom"):
            with bounded_solver():
                _, meta = blind(
                    Path("."),
                    scene,
                    photo,
                    Polygon(obj["ring"], obj.get("holes") or []),
                    g,
                    stepped=True,
                    optics=optics,
                )
            assert meta.get("tiles") == original["eave"].get("tiles")
        audit = []
        graph = trace(
            photo,
            roof,
            g,
            optics,
            original["lines"],
            pitch_junctions=True,
            review=True,
            audit=audit,
        )
        file = WORK / "verified-candidates" / "mooroolbark" / (uid + ".json")
        write(file, audit)
        out[uid] = dict(
            lines=[q for q in graph["lines"] if not q.get("reviewOnly")],
            review=[q for q in graph["lines"] if q.get("reviewOnly")],
            source=scene["image_sha256"],
            pool=digest(file),
        )
    write(LOCAL, out)
    write(
        OUT / "mooroolbark-verified-seal.json",
        dict(
            parent=digest(bench.WORK / "mooroolbark-after.json"),
            model=digest(evidence.CARD),
            predictions=digest(LOCAL),
        ),
    )


def local_score(marks, lines, frame, complete):
    results = {}
    for k in field.KINDS:
        pts = [
            (np.c_[line["points"], [1, 1]] @ frame).tolist() for line in lines if line["kind"] == k
        ]
        ref = [("valley" if t == k else "hip", xy) for t, xy in marks if t in field.KINDS]
        c = signed.compare(ref, pts, complete)
        m = measure([xy for t, xy in marks if t == k], pts)
        results[k] = dict(
            marked=c["marked"],
            matched=c["matched"],
            missed=c["missed"],
            false=c["confirmedFalsePositives"],
            unresolved=c["unresolved"],
            full=len(m["whole"]),
            coveredM=c["matchedM"],
            markedM=c["markedM"],
        )
    return results


def long_ridge(marks, b, a, pool, frame):
    target = max((xy for k, xy in marks if k == "ridge"), key=lambda p: LineString(p).length)
    ref = np.array(target)
    truth = LineString(ref)

    def world(line):
        return np.c_[line["points"], [1, 1]] @ frame

    u = (ref[1] - ref[0]) / truth.length
    comparable = []
    for rank, q in enumerate(pool, 1):
        seg = world(q)
        v = seg[1] - seg[0]
        size = np.linalg.norm(v)
        if size < 0.5 * truth.length or abs(u @ v) < size * np.cos(np.deg2rad(10)):
            continue
        distance = np.linalg.norm(ref - seg, axis=1)
        reversed_dist = np.linalg.norm(ref - seg[::-1], axis=1)
        gaps = min((distance, reversed_dist), key=max)
        if max(gaps) > 5:
            continue
        m = measure([target], [seg.tolist()])
        comparable.append(
            dict(
                kind=q["kind"],
                score=q["score"],
                rank=rank,
                family=q["family"],
                lengthM=size,
                endpointErrorsM=gaps.tolist(),
                coveredM=m["coveredM"],
                match=bool(m["matches"]),
                full=bool(m["whole"]),
                points=q["points"],
            )
        )
    closest = min(comparable, key=lambda q: max(q["endpointErrorsM"]), default=None)

    def score(lines):
        pts = [world(q).tolist() for q in lines if q["kind"] == "ridge"]
        m = measure([target], pts)
        return dict(coveredM=m["coveredM"], matched=bool(m["matches"]), full=bool(m["whole"]))

    if closest:
        closest["crossings"] = intersections(world(closest), b, world)
    matching = [q for q in comparable if q["kind"] == "ridge" and q["match"]]
    return dict(
        markedM=truth.length,
        before=score(b),
        after=score(a["lines"]),
        withReview=score(a["lines"] + a["review"]),
        matchingRidgeCandidates=len(matching),
        closest=closest,
        bestScoredMatchingRidge=max(matching, key=lambda q: q["score"], default=None),
        crossingPrior=intersections(ref, b, world),
    )


def intersections(ref, lines, world):
    result = []
    truth = LineString(ref)
    for q in lines:
        p = world(q)
        ln = LineString(p)
        if not truth.crosses(ln):
            continue
        cross = np.array(truth.intersection(ln).coords[0])
        nearest = np.linalg.norm(np.concatenate((p, ref)) - cross, axis=1).min()
        result.append(
            dict(
                kind=q["kind"],
                id=q.get("id"),
                nearestEndpointM=round(nearest, 3),
                blocks=bool(nearest > 0.4),
            )
        )
    return result


def render(photo, shape, marks, b, a, frame, detail):
    inv = np.linalg.inv(np.c_[frame, [0, 0, 1]])
    ridges = [q for k, q in marks if k == "ridge"]
    ref = max(ridges, key=lambda p: LineString(p).length)
    human = (np.c_[ref, [1, 1]] @ inv)[:, :2]
    xmin, ymin, xmax, ymax = Polygon(shape["ring"]).bounds
    margin = max(xmax - xmin, ymax - ymin) * 0.07
    box = tuple(np.rint([xmin - margin, ymin - margin, xmax + margin, ymax + margin]).astype(int))
    colors = {"ridge": "#90ff9a", "valley": "#ed9af8", "hip": "#83d8ff"}

    def display(lines):
        return [(q["points"], colors[q["kind"]]) for q in lines if q["kind"] in colors]

    candidate = detail["closest"]
    if candidate and candidate["kind"] == "ridge":
        board(
            OUT / "7-greenville-ridge.jpg",
            [
                ("Source aerial", photo, box, [], "Original capture"),
                (
                    "Generated ridge",
                    photo,
                    box,
                    [(candidate["points"], "#ffbd62")],
                    f"{candidate['lengthM']:.2f} m candidate",
                ),
                (
                    "Human edit",
                    photo,
                    box,
                    [(human, "#91ffa1")],
                    f"{detail['markedM']:.2f} m signed ridge",
                ),
                (
                    "Endpoints compared",
                    photo,
                    box,
                    [(candidate["points"], "#ffbd62"), (human, "#91ffa1")],
                    "Endpoint gaps "
                    + " / ".join(f"{n:.2f} m" for n in candidate["endpointErrorsM"]),
                ),
            ],
            "7 Greenville Street  ·  Orange shows the generated candidate selected for comparison after scoring. Green shows the human mark.",
        )
    board(
        OUT / "7-greenville.jpg",
        [
            ("Source aerial", photo, box, [], "Original image and fitted roof crop"),
            ("Earlier automatic", photo, box, display(b), "Ridges in green, valleys in pink"),
            ("New automatic", photo, box, display(a["lines"]), "Hips in blue"),
            (
                "Signed long ridge",
                photo,
                box,
                [(human, "#8effa9")],
                f"{detail['markedM']:.1f} m in the human edit",
            ),
        ],
        "7 Greenville Street, Mooroolbark  ·  All panels use the same source pixels. The signed lines are used only for scoring.",
    )


def grade():
    seal = read(OUT / "mooroolbark-verified-seal.json")
    assert (
        seal["model"] == digest(evidence.CARD)
        and seal["predictions"] == digest(LOCAL)
        and seal["parent"] == digest(bench.WORK / "mooroolbark-after.json")
    )
    old, new = previous(), read(LOCAL)
    rows = []
    long = None
    for r, scene, obj, _, checked, photo in signed.human_cases(Path("data")):
        uid = obj["id"]
        frame = np.asarray(scene["pixel_to_meters"])
        review = read(Path("data/scenes") / scene["id"] / "review.json")
        edit = next(o for o in review["objects"] if o["id"] == r["reviewObject"])["roof_line_edits"]
        marks = signed.reviewed_segments(edit)
        b, a = old[uid]["lines"], new[uid]
        assert a["source"] == scene["image_sha256"]
        rows.append(
            dict(
                id=uid,
                title=scene["title"],
                complete=checked,
                before=local_score(marks, b, frame, checked),
                after=local_score(marks, a["lines"], frame, checked),
                withReview=local_score(marks, a["lines"] + a["review"], frame, checked),
                reviewCount=len(a["review"]),
                reviewSha256=r["reviewSha256"],
            )
        )
        if uid == LONG_ROOF:
            file = WORK / "verified-candidates" / "mooroolbark" / (uid + ".json")
            assert digest(file) == a["pool"]
            pool = sorted(read(file), key=lambda q: -q["score"])
            long = long_ridge(marks, b, a, pool, frame)
            shape = read(bench.LOCAL)[uid]
            render(photo, shape["outline"] or shape["eave"], marks, b, a, frame, long)
    report = dict(
        roofs=len(rows),
        complete=sum(r["complete"] for r in rows),
        cases=rows,
        longRidge=long,
        reviewCount=sum(r["reviewCount"] for r in rows),
    )
    report["total"] = {
        s: {k: bench.accumulated(r[s][k] for r in rows) for k in field.KINDS}
        for s in ("before", "after", "withReview")
    }
    write(OUT / "mooroolbark-results.json", report)
    print("Graded", len(rows), "signed records", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("draw", "grade"))
    {"draw": draw, "grade": grade}[cli.parse_args().stage]()
