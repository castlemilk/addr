"""Freeze the two review modes in scene coordinates and score signed Mooroolbark line edits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import evaluate_valleys as signed
from .. import query_small_eaves as live
from ..roof_skeleton_events import bounded_solver
from .bench_valley_path_ranking import EXTRA, OUT
from .small_eave_returns import digest, metric, read, write


def drawing(job):
    row, ranked = job
    cv2.setNumThreads(1)
    with bounded_solver():
        result = live.query(
            Path("."),
            row["scene"],
            row["modelObject"],
            row["signature"],
            path_review=True,
            ranked_paths=ranked,
        )
    return record(row, result, result.get("modelRetrace", {}))


def record(row, result, graph):
    picks = graph.get("missingValleyPaths", [])
    assert all("kind" not in p for p in picks)
    return row["modelObject"], dict(
        scene=row["scene"],
        source=result["sourceSha256"],
        outline=result.get("outlineBasis"),
        eave=result["automaticEave"],
        lines=graph.get("lines", []),
        proposals=picks,
        status=result["status"],
        version=graph.get("missingPathModel"),
        **({"lighting": graph["lightingReview"]} if "lightingReview" in graph else {}),
    )


def freeze(which):
    rows = read(signed.HUMANS)["cases"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        decisions = dict(pool.map(drawing, [(row, which == "after") for row in rows]))
    seal(decisions, EXTRA, OUT, which)


def seal(decisions, extra, out, which):
    file = extra / ("mooroolbark-" + which + ".json")
    write(file, decisions)
    write(
        out / ("mooroolbark-" + which + "-seal.json"),
        dict(roofs=len(decisions), choices=digest(file)),
    )


def freeze_shadow_pair(extra, out):
    """Evaluate both rankers on identical in-memory imagery even if archive availability changes."""
    from .. import valley_path_ranking

    baseline, challenger = {}, {}
    cv2.setNumThreads(1)
    propose = live.missing_paths
    for row in read(signed.HUMANS)["cases"]:
        previous = {}

        def both(*args, previous=previous, **kwargs):
            previous.update(
                propose(*args, **{**kwargs, "shadow": False, "guarded": False, "ranked": True})
            )
            return propose(*args, **kwargs)

        with patch.object(live, "missing_paths", both), bounded_solver():
            result = live.query(
                Path("."), row["scene"], row["modelObject"], row["signature"], guarded_paths=True
            )
        graph = result["modelRetrace"]
        assert (
            previous["missingPathModel"] == valley_path_ranking.VERSION
            and graph["missingPathModel"] == live.LIGHT_REVIEW_VERSION
        )
        uid, current = record(row, result, graph)
        challenger[uid] = current
        original_graph = {k: v for k, v in graph.items() if k != "lightingReview"}
        _, baseline[uid] = record(row, result, {**original_graph, **previous})
    seal(baseline, extra, out, "before")
    seal(challenger, extra, out, "after")


def grade(*, entries=None, destination=OUT, reviewed_only=False):
    store = {}
    if entries is None:
        entries = {name: (EXTRA, OUT, name) for name in ("before", "after")}
    for which, (extra, out, name) in entries.items():
        file = extra / ("mooroolbark-" + name + ".json")
        assert digest(file) == read(out / ("mooroolbark-" + name + "-seal.json"))["choices"]
        store[which] = read(file)
    rows = []
    for rc, scene, obj, marks, checked, _ in signed.human_cases(Path("data")):
        uid = obj["id"]
        before, after = (store[w][uid] for w in ("before", "after"))
        assert before["source"] == after["source"] == scene["image_sha256"]
        for attr in ("eave", "lines", "outline"):
            assert before[attr] == after[attr], (uid, attr)
        r = dict(
            id=uid,
            scene=scene["id"],
            complete=checked,
            signedEdit=rc["reviewSha256"],
            referenceLineCount=sum(k == "valley" for k, _ in marks),
        )
        if "lighting" in after:
            r["lighting"] = after["lighting"]
        if reviewed_only:
            review = read(Path("data/scenes") / rc["scene"] / "review.json")
            assert digest(Path("data/scenes") / rc["scene"] / "review.json") == rc["reviewSha256"]
            edited = next(o for o in review["objects"] if o["id"] == rc["reviewObject"])
            marks = signed.reviewed_segments(edited["roof_line_edits"])
            r["savedValleys"] = r["referenceLineCount"]
            r["referenceLineCount"] = sum(kind == "valley" for kind, _ in marks)
        for w in ("before", "after"):
            d = store[w][uid]
            suggestions = [{**q, "kind": "valley"} for q in d["proposals"]]
            val = signed.valleys(d["lines"] + suggestions, np.asarray(scene["pixel_to_meters"]))
            r[w] = dict(**signed.compare(marks, val, checked), checks=len(suggestions))
        if after.get("outline") and after["outline"].get("ring"):
            o = after["outline"]
            e = after["eave"]
            g = signed.network.grid(scene)[1]
            r["eave"] = dict(
                revision=o["revision"],
                humanOutlineSha256=o["sha256"],
                **metric(
                    Polygon(o["ring"], o.get("holes") or []),
                    Polygon(e["ring"], e.get("holes") or []),
                    g,
                ),
            )
        rows.append(r)
    write(
        destination / ("mooroolbark-reviewed.json" if reviewed_only else "mooroolbark.json"),
        dict(
            roofs=len(rows),
            cases=rows,
            complete=sum(r["complete"] for r in rows),
            **{w: {k: sum(r[w][k] for r in rows) for k in rows[0][w]} for w in ("before", "after")},
        ),
    )


def candidate_audit():
    pool_file = EXTRA / "local-all-paths.json"
    batch = read(pool_file)
    # Freeze selection before human line references are opened below.
    frozen = digest(pool_file)
    rosters = {r["object"]: r for r in batch["roofsWithPaths"]}
    local = read(EXTRA / "mooroolbark-after.json")
    assert (
        digest(EXTRA / "mooroolbark-after.json")
        == read(OUT / "mooroolbark-after-seal.json")["choices"]
    )
    rows = []
    for rec, scene, obj, marks, checked, _ in signed.human_cases(Path("data")):
        uid = obj["id"]
        pool = rosters[uid]
        d = local[uid]
        assert (
            pool["source"] == d["source"] == scene["image_sha256"]
            and pool["signature"] == rec["signature"]
        )
        frame = np.asarray(scene["pixel_to_meters"])
        auto = signed.valleys(d["lines"], frame)
        options = pool["paths"]
        prop = signed.valleys([{**p, "kind": "valley"} for p in options], frame)
        truth = [p for kind, p in marks if kind == "valley"]
        absent = [
            i
            for i in range(len(truth))
            if i not in {a for a, _ in signed.line_match_pairs(truth, auto)}
        ]
        # Assign distinct paths to distinct absent marks; a single line cannot count twice.
        remaining = [truth[i] for i in absent]
        matches = signed.line_match_pairs(remaining, prop)
        order = sorted(range(len(options)), key=lambda j: -options[j]["score"])
        recoverable = [
            dict(mark=absent[i], rankOnRoof=order.index(j) + 1, score=options[j]["score"])
            for i, j in matches
        ]
        picks = [{**p, "kind": "valley"} for p in batch["selected"] if p["object"] == uid]
        rows.append(
            dict(
                scene=scene["id"],
                object=uid,
                paths=len(prop),
                missed=absent,
                withCandidate=recoverable,
                withoutCandidate=len(absent) - len(matches),
                oneCheck=signed.compare(marks, auto + signed.valleys(picks, frame), checked),
            )
        )
    assert frozen == digest(pool_file)
    write(
        OUT / "mooroolbark-candidates.json",
        dict(
            pool=frozen,
            cases=rows,
            missed=sum(len(r["missed"]) for r in rows),
            withCandidate=sum(len(r["withCandidate"]) for r in rows),
            withoutCandidate=sum(r["withoutCandidate"] for r in rows),
            oneCheck=batch["selected"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("before", "after", "grade", "candidates", "shadow"))
    action = p.parse_args().action
    if action == "shadow":
        from . import shadow_valley_bench as lighting

        freeze_shadow_pair(lighting.TMP, lighting.OUT)
        for reviewed_only in (False, True):
            grade(
                entries={w: (lighting.TMP, lighting.OUT, w) for w in ("before", "after")},
                destination=lighting.OUT,
                reviewed_only=reviewed_only,
            )
    elif action == "grade":
        grade()
    elif action == "candidates":
        candidate_audit()
    else:
        freeze(action)
