"""Reproduce the five local human-edit comparisons and the fixed-eave, 672-roof valley replay."""

import argparse
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .. import pitch_outlet_model, small_roof_elbows
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..fieldwork_roof_outline import fits_eave, linked_property
from ..query_small_eaves import blind
from ..scene_roof_network import grid, read_source
from .check_small_roof_returns import EARLIER, OUT, WORK, zipped
from .small_eave_returns import PICTURED, digest, read, write
from .valley_span_metrics import measure


def valley_stats(reference, lines, g, other=None):
    proposed = [(np.array(q["points"]) * g).tolist() for q in lines if q["kind"] == "valley"]
    result = measure(reference, proposed)
    pairs = line_match_pairs(reference, proposed)
    used = {j for _, j in pairs}
    remaining = [p for j, p in enumerate(proposed) if j not in used]
    stats = dict(
        marked=len(reference),
        missed=len(reference) - len(used),
        full=len(result["whole"]),
        coveredM=result["coveredM"],
        markedM=result["markedM"],
    )
    if other is None:
        return {**stats, "false": len(remaining)}
    wrong = len(line_match_pairs(other, remaining))
    return {
        **stats,
        "matched": len(used),
        "falseOnMarkedType": wrong,
        "unconfirmed": len(remaining) - wrong,
    }


def local():
    examples = read(EARLIER.with_name("roof-plane-network-v38") / "examples.json")["local"]
    earlier = {r["id"]: r for r in zipped(EARLIER / "drawings.json.gz") if r["panel"] == "human"}
    archived = {r["id"]: r for r in zipped(EARLIER / "scores.json.gz") if r["panel"] == "human"}
    predictions = []
    for example in examples:
        uid = example["id"]
        if uid == PICTURED:
            continue
        scene_id = parse_qs(urlsplit(example["viewer"]).query)["scene"][0]
        folder = Path("data/scenes") / scene_id
        scene = read(folder / "latest.json")
        obj = next(o for o in scene["objects"] if o["id"] == uid)
        g = grid(scene)[1]
        photo = read_source(folder, scene)
        seed = Polygon(obj["ring"], obj.get("holes") or [])
        fit, log = blind(Path("."), scene, photo, seed, g)
        before = pitch_outlet_model.predict(photo, seed, g)

        def geometry(graph):
            return [(q["kind"], q["points"]) for q in graph["lines"]]

        if geometry(before) != geometry(earlier[uid]["v50.1"]):
            raise ValueError("The v50.1 drawing does not reproduce on the source")
        candidate = (
            before if fit.equals_exact(seed, 1e-6) else pitch_outlet_model.predict(photo, fit, g)
        )
        after = small_roof_elbows.review_bent_valleys(candidate, g)
        if not fits_eave(after, fit, g):
            raise ValueError("The drawing does not fit the proposed eave")
        address = example["address"]
        if address.startswith("Mooroolbark tile"):
            prop = linked_property(Path("."), scene_id + "/" + uid)
            if prop:
                address = prop["title"].split(" MOOROOLBARK")[0].title()
        predictions.append(
            dict(
                id=uid,
                scene=scene_id,
                address=address,
                g=g,
                photo=scene["image_sha256"],
                seed=list(seed.exterior.coords),
                automaticEave=list(fit.exterior.coords),
                method=log["method"],
                source=log["source"],
                before=before["lines"],
                after=after["lines"],
            )
        )
    write(WORK / "local-frozen.json", predictions)
    scores = []
    for row in predictions:
        uid = row["id"]
        folder = Path("data/scenes") / row["scene"]
        path = folder / "review.json"
        if digest(path) != archived[uid]["reviewSha256"]:
            raise ValueError("A human drawing changed after the v50.1 benchmark")
        items = [o for o in read(path)["objects"] if o.get("roof_line_edits")]
        obj = next((o for o in items if o["id"] == uid), None)
        if obj is None:
            if len(items) != 1:
                raise ValueError("Ambiguous human drawing")
            obj = items[0]
        edits = obj["roof_line_edits"]

        def lines(e):
            return [
                (q["kind"], np.array([e["vertices"][q["a"]][:2], e["vertices"][q["b"]][:2]]))
                for q in e["edges"]
            ]

        def identity(kind, p):
            return kind, tuple(sorted(tuple(v) for v in np.round(p, 4)))

        old = {identity(k, p) for k, p in lines(edits["baseline"])}
        matrix = read(folder / "latest.json")["meters_to_pixel"]
        edited = [
            (k, (np.column_stack((p, [1, 1])) @ matrix * row["g"]).tolist())
            for k, p in lines(edits)
            if k in ("valley", "ridge", "hip") and identity(k, p) not in old
        ]
        target = [p for k, p in edited if k == "valley"]
        other = [p for k, p in edited if k != "valley"]
        stat = {k: row[k] for k in ("id", "scene", "address", "method", "source")}
        for version in ("before", "after"):
            stat[version] = valley_stats(target, row[version], row["g"], other)
        if (
            stat["before"]["matched"]
            != archived[uid]["localSource"]["edited"]["v50.1"]["valley"]["matched"]
        ):
            raise ValueError("Different baseline human matches")
        scores.append({**stat, "humanReview": digest(path)})
    write(OUT / "mooroolbark-folds.json", scores)


def replay():
    from .heldout_valley_roofs import surveyed_valleys

    score = {r["id"]: r for r in zipped(EARLIER / "scores.json.gz")}
    archive = EARLIER / "drawings.json.gz"
    if digest(archive) != read(EARLIER / "drawing-seal.json")["drawings"]:
        raise ValueError("Changed v50.1 drawings")
    roots = {
        p: Path(".run/aerial-valleys-v49") / p / "unseen"
        for p in ("southwest", "northwest", "confirmation")
    }
    roots["wing-confirmation"] = Path(".run/roof-wing-channels-v48/confirmation/unseen")
    roots["connected-pitch-confirmation"] = Path(".run/roof-junction-graph-v50/unseen")
    changed = []
    totals = {v: Counter() for v in ("before", "after")}
    fields = ("marked", "missed", "false", "full", "coveredM", "markedM")
    for row in zipped(archive):
        if row["panel"] == "human":
            continue
        old = row["v50.1"]
        new = small_roof_elbows.review_bent_valleys(old, row["g"])
        baseline = {k: score[row["id"]]["v50.1"]["valley"][k] for k in fields}
        totals["before"].update({**baseline, "roofs": 1})
        if old is new:
            totals["after"].update({**baseline, "roofs": 1})
        else:
            changed.append((row, old, new, baseline))
    write(
        WORK / "replay-before-labels.json",
        {r["id"]: [q["id"] for q in n["lines"] if q["kind"] == "valley"] for r, _, n, _ in changed},
    )
    result = []
    for r, old, new, baseline in changed:
        g = r["g"]
        tri = np.array(dict(read(roots[r["panel"]] / (r["tile"] + ".roofs.json")))[r["id"]])
        footprint = unary_union([Polygon(t[:, :2]) for t in tri])
        x, _, _, y = footprint.bounds
        edges = unary_union([Polygon(f["ring"], f["holes"]) for f in old["roofFaces"]])
        shift = np.array(edges.bounds[:2]) - np.array([x / g - 0.5, (1000 - y) / g - 0.5])
        truth = np.array(surveyed_valleys(tri), dtype=float).reshape(-1, 2, 2)
        truth[:, :, 1] = 1000 - truth[:, :, 1]
        truth = ((truth / g - 0.5 + shift) * g).tolist()
        before = valley_stats(truth, old["lines"], g)
        if any(abs(before[k] - baseline[k]) > 0.003 for k in fields):
            raise ValueError("Valley registration mismatch")
        after = valley_stats(truth, new["lines"], g)
        totals["after"].update({**after, "roofs": 1})
        result.append(dict(id=r["id"], panel=r["panel"], before=before, after=after))
    write(OUT / "valley-replay.json", {**totals, "changed": result, "archive": digest(archive)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("local", "replay"))
    args = p.parse_args()
    if args.stage == "local":
        local()
    else:
        replay()
