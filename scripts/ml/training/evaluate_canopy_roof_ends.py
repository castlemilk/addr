"""Replay the sealed pitched drawings on their original photographs and score changed predictions."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .. import canopy_roof_ends as model
from . import evaluate_pitch_outlets as archive

OUTPUT = Path("docs/mooroolbark-residential/canopy-roof-ends")


def totals(rows):
    result = {}
    for kind in ("ridge", "hip", "valley"):
        result[kind] = {
            key: round(sum(row[kind][key] for row in rows), 3)
            for key in ("marked", "missed", "false", "unconfirmed", "coveredM", "markedM")
        }
    return result


def automatic_drawings(predict=model.complete_field):
    """Run the same correction on the independently sealed automatic line-field predictions."""
    from . import report_endpoint_choice as trial

    scored, changes = [], []
    for group in trial.batch.fresh():
        folder = trial.aerial.WORK / group
        saved = trial.sealed(group)
        predictions = {}
        for _, row in trial.bench.jobs([group]):
            uid = row["id"]
            im, peers = trial.aerial.photographs(folder, row)
            path = folder / "graphs" / (uid + ".json")
            if saved[uid]["eave"] != trial.digest(path) or saved[uid]["photo"] != row["photo"]:
                raise ValueError("Automatic drawing and eave use different inputs")
            basis = trial.read(path)
            roof = Polygon(basis["ring"], basis.get("holes") or [])
            lines = [
                {**q, "id": q.get("id") or f"line-{i}"} for i, q in enumerate(saved[uid]["lines"])
            ]
            before = dict(lines=lines)
            opts = dict(image=im, views=peers, factor=1, origin=(0, 0))
            after = predict(im, roof, row["g"], before, optics=opts)
            predictions[uid] = (before, after)
            if "canopyCompletion" in after:
                changes.append(dict(id=uid, group=group, decisions=after["canopyCompletion"]))
        answers = trial.read(folder / "answers.json")
        for _, row in trial.bench.jobs([group]):
            uid = row["id"]
            ref = trial.refs(group, row, answers[uid])
            before, after = predictions[uid]
            base = trial.bench.scored(ref, before["lines"], row["g"])
            score = base if after is before else trial.bench.scored(ref, after["lines"], row["g"])
            scored.append((base, score))
    return dict(
        roofs=len(scored),
        changes=changes,
        **{
            name: {
                kind: trial.bench.accumulated(r[i][kind] for r in scored)
                for kind in ("hip", "ridge", "valley")
            }
            for i, name in enumerate(("before", "after"))
        },
    )


def interrupted_hips():
    """Clip the ends of surveyed hip pairs and score their recovery using only the stubs and eave."""
    counts = Counter()
    cases = []
    for panel, sheet in [
        (archive.old.roster.KEY, archive.old.roster.SHEET),
        (archive.geo.KEY, archive.geo.SHEET),
    ]:
        with archive.geo.area(panel), archive.old.roster.area(panel) as key:
            for tile in sheet.tiles:
                for (
                    uid,
                    _,
                    roof,
                    g,
                    reference,
                    _,
                    _,
                ) in archive.old.prior.original.base.trial.reference.references(key, tile):
                    counts["roofsScreened"] += 1
                    if roof.interiors:
                        continue
                    rim = np.array(roof.exterior.coords[:-1])
                    arms = []
                    for line in reference["hip"]:
                        if len(line) != 2:
                            continue
                        xy = np.array(line)[:, :2]
                        distances = np.linalg.norm(xy[:, None] - rim[None], axis=2) * g
                        outer, inner = np.argsort(distances.min(axis=1))
                        if distances[outer].min() <= 0.18 and distances[inner].min() >= 1:
                            arms.append((distances[outer].argmin(), xy[outer], xy[inner]))
                    for left, right in combinations(arms, 2):
                        i, a, p = left
                        j, b, q = right
                        if abs(i - j) not in (1, len(rim) - 1) or np.linalg.norm(p - q) * g > 0.08:
                            continue
                        apex = (p + q) / 2
                        signed = np.array([a, b])
                        lengths = np.linalg.norm(signed - apex, axis=1) * g
                        if min(lengths) < 2 or max(lengths) > 14:
                            continue
                        tips = apex + 0.7 * (signed - apex)
                        # Target endpoint coordinates never enter the prediction. The canopy
                        # is one broad strip across the roof end, like a crown overlapping it.
                        eave = LineString([rim[i], rim[j]])
                        shade = eave.buffer(eave.distance(Point(apex)) * 0.40)
                        before = dict(
                            lines=[
                                dict(id=str(k), kind="hip", points=[apex.tolist(), tip.tolist()])
                                for k, tip in enumerate(tips)
                            ]
                        )
                        after = model.continue_hips(roof, g, before, [shade])
                        row = dict(
                            id=uid,
                            tile=tile,
                            corners=[int(i), int(j)],
                            markedM=round(float(lengths.sum()), 3),
                        )
                        for name, graph in (("before", before), ("after", after)):
                            ends = np.array([s["points"][1] for s in graph["lines"]])
                            errors = np.linalg.norm(ends - signed, axis=1) * g
                            # Project onto the marked span, bounded by its actual length.
                            measured = (
                                np.einsum("ij,ij->i", ends - apex, signed - apex) * g**2 / lengths
                            )
                            row[name] = dict(
                                full=int(np.count_nonzero(errors <= 0.25)),
                                coveredM=round(float(np.clip(measured, 0, lengths).sum()), 3),
                            )
                        cases.append(row)
    return dict(
        roofsScreened=counts["roofsScreened"],
        roofsWithPairs=len({r["id"] for r in cases}),
        pairs=len(cases),
        markedM=round(sum(r["markedM"] for r in cases), 2),
        **{
            v: {k: round(sum(r[v][k] for r in cases), 2) for k in ("full", "coveredM")}
            for v in ("before", "after")
        },
        cases=cases,
    )


def replay():
    source = archive.OUT / "drawings.json.gz"
    seal = json.loads((archive.OUT / "drawing-seal.json").read_bytes())
    if hashlib.sha256(source.read_bytes()).hexdigest() != seal["drawings"]:
        raise ValueError("Frozen baseline has changed")
    saved = {r["id"]: r for r in archive.saved(archive.OUT / "scores.json.gz")}
    buckets = defaultdict(dict)
    for row in archive.saved(source):
        buckets[row["panel"], row["tile"]][row["id"]] = row
    groups = defaultdict(list)
    changes = []
    for (panel, tile), cases in buckets.items():
        frozen, seen = {}, set()
        with archive.geo.area(panel), archive.old.roster.area(panel) as key:
            for uid, im, roof, g in archive.old.prior.original.base.trial.frames.frames(key, tile):
                row = cases[uid]
                if archive.old.fingerprint(im, roof, g) != row["input"]:
                    raise ValueError(f"Different original input for {uid}")
                before = row[archive.STUDY]
                after = model.complete(im, roof, g, before)
                if after is not before:
                    frozen[uid] = after
                seen.add(uid)
            if seen != cases.keys():
                raise ValueError(f"Incomplete panel {panel}, tile {tile}")
            scores = {}
            if frozen:
                for (
                    uid,
                    _,
                    roof,
                    g,
                    ref,
                    complete,
                    grid,
                ) in archive.old.prior.original.base.trial.reference.references(key, tile):
                    if uid in frozen:
                        scores[uid] = archive.old.judge.score_graph(
                            frozen[uid], roof, g, ref, complete, grid
                        )
                        changes.append(
                            dict(panel=panel, id=uid, decisions=frozen[uid]["canopyCompletion"])
                        )
                if scores.keys() != frozen.keys():
                    raise ValueError("Missing survey for a changed prediction")
        for uid in cases:
            reference = saved[uid][archive.STUDY]
            groups[panel].append((reference, scores.get(uid, reference)))
        print(panel, tile, len(cases), len(frozen), flush=True)

    def group(rows):
        return dict(
            roofs=len(rows), before=totals([a for a, _ in rows]), after=totals([b for _, b in rows])
        )

    summary = dict(
        model=model.VERSION,
        engineSha256=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest(),
        baseline=archive.STUDY,
        baselineSha256=seal["drawings"],
        surveyed=group([row for name, rows in groups.items() if name != "human" for row in rows]),
        mooroolbark=group(groups["human"]),
        panels={p: len(v) for p, v in groups.items()},
        changedByPanel=dict(Counter(r["panel"] for r in changes)),
        changes=changes,
        interruptedHips=interrupted_hips(),
        automatic=automatic_drawings(),
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    replay()
