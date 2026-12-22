"""Read adjoining exterior boundaries in a common native photo, then grade far-side segments separately."""

import argparse

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from .. import ridge_adjoining_roof as model
from . import crest_continuation_roofs as data
from . import learn_crest_continuation as fit
from .valley_span_metrics import measure

old, OUT, WORK = data.old, data.OUT, data.WORK
FOCUS = "ID_CFE1786C-5D41-4141-BFFB-DE0390CFEFCD"


def shifted(poly, shift):
    return dict(
        ring=(np.asarray(poly.exterior.coords) + shift).round(5).tolist(),
        holes=[(np.asarray(q.coords) + shift).round(5).tolist() for q in poly.interiors],
    )


def source_context(row, survey):
    g = row["metresPerPixel"]
    org = np.array(row["pixelOrigin"])
    orig = model.footprint(row["eave"])
    shape = (np.asarray(orig.bounds).reshape(2, 2) - org) * [g, -g]
    low = shape.min(0) - 0.5
    high = shape.max(0) + 0.5
    neighbours = []
    for uid, mesh in survey.items():
        if uid == row["id"]:
            continue
        tri = np.asarray(mesh)
        xy = tri[:, :, :2].reshape(-1, 2)
        if np.any(xy.max(0) < low) or np.any(xy.min(0) > high):
            continue
        rim = union_all([Polygon(x[:, :2]) for x in tri])
        rim = rim.simplify(0.45, preserve_topology=True)
        if rim.geom_type != "Polygon" or not 20 < rim.area < 1300:
            continue
        poly = affine_transform(rim, [1 / g, 0, 0, -1 / g, *org])
        poly = model.footprint(shifted(poly, np.zeros(2)))
        if (
            poly is not None
            and orig.distance(poly) * g <= 0.15
            and orig.intersection(poly).area * g * g <= 0.8
        ):
            neighbours.append((uid, poly))
    if not neighbours:
        return None
    all_bounds = np.array([v.bounds for v in [orig, *[p for _, p in neighbours]]])
    lo = np.floor(all_bounds[:, :2].min(0) - 25).astype(int)
    hi = np.ceil(all_bounds[:, 2:].max(0) + 25).astype(int)
    xy = np.array(row["window"][:2])
    lo = np.maximum(lo, -xy)
    hi = np.minimum(hi, 10000 - xy)
    if max(hi - lo) > 1300:
        return None
    win = Window(*(lo + xy).tolist(), *(hi - lo).tolist())
    with rasterio.open(row["sourcePath"]) as f:
        im = Image.fromarray(f.read((1, 2, 3), window=win).transpose(1, 2, 0))
    adj = [dict(id=uid, eave=shifted(p, -lo)) for uid, p in neighbours]
    return im, shifted(orig, -lo), adj, -lo, list(win.flatten())


def shift_lines(lines, shift):
    return [dict(q, points=(np.array(q["points"]) + shift).tolist()) for q in lines]


def independent_context(adjacent, window):
    file = OUT / "independent-adjoining-drawings.jsonl"
    if not file.exists():
        return adjacent
    draws = {q["id"]: q for q in old.corpus.records(file)}
    result = []
    for item in adjacent:
        d = draws.get(item["id"])
        if d is None:
            result.append(item)
            continue
        shift = np.array(d["window"][:2]) - np.array(window[:2])
        result.append(
            dict(item, independentRidges=shift_lines(d["lines"], shift), independentChip=d["chip"])
        )
    return result


def focus():
    row = next(
        r for r in old.read(data.data.prior.OUT / "replication-photos.json") if r["id"] == FOCUS
    )
    survey = data.data.native.source.survey(row["spatialGroup"])
    img, shell, adj, shift, window = source_context(row, survey)
    jobs, _ = data.prior.historical()
    b = next(b for _, _, r, b in jobs if r["id"] == FOCUS)
    features = shift_lines(b["upstream"], shift)
    native = old.read(data.data.OUT / "short-ridge.json")
    confirmed = (shift + np.array(native["after"]["points"][1])).tolist()
    item = dict(
        eave=shell,
        metresPerPixel=row["metresPerPixel"],
        lines=features,
        adjoiningRoofs=independent_context(adj, window),
        confirmedObstructions=[dict(kind="chimney", confirmed=True, point=confirmed)],
    )
    img.save(OUT / "chimney-native.png")
    old.corpus.save(OUT / "chimney-input.json", item)
    old.corpus.save(
        OUT / "chimney-blind-input.json",
        {k: v for k, v in item.items() if k != "confirmedObstructions"},
    )
    old.corpus.save(WORK / "chimney-frame.json", dict(row=row, shift=shift.tolist(), window=window))


def grade_focus():
    ctx = old.read(WORK / "chimney-frame.json")
    row = ctx["row"]
    shift = np.array(ctx["shift"])
    g = row["metresPerPixel"]
    geo = old.read(OUT / "chimney-blind-input.json")
    out = old.read(OUT / "chimney-drawing.json")
    old_d = old.read(WORK / "chimney-before.json")
    adj = out["adjoiningRidges"]
    # The far-side survey is opened only after inference on the original pixels.
    origin = np.array(row["pixelOrigin"]) + shift
    regs = [dict(row, id=q["id"], pixelOrigin=origin.tolist()) for q in geo["adjoiningRoofs"]]
    truth = data.prior.base.previous.previous.survey_refs(regs)
    matches = []
    for seg in adj:
        axis = np.array(seg["points"]) * g
        ref = [
            np.array(q["points"]) * g for q in truth[seg["component"]][1] if q["kind"] == "ridge"
        ]
        found = fit.matching(axis, ref)
        matches.append(
            dict(
                component=seg["component"],
                drawnM=float(np.linalg.norm(axis[1] - axis[0])),
                decision=seg["decision"],
                surveyedRidge=found is not None,
                endpointErrorsM=[]
                if found is None
                else np.linalg.norm(axis - found[1], axis=1).tolist(),
                mark=None if found is None else (found[1] / g).tolist(),
            )
        )
    img = Image.open(OUT / "chimney-native.png")
    automatic = model.find(
        img, model.footprint(geo["eave"]), g, out["lines"], geo["adjoiningRoofs"]
    )
    if automatic != adj or "confirmedObstructions" in geo:
        raise ValueError("Unassisted replay differs from the sealed drawing")
    old.corpus.save(
        OUT / "chimney-check.json",
        dict(
            nativeWindow=ctx["window"],
            tile=row["sourceSha256"],
            image=model.base.core.parent.whole.sha(OUT / "chimney-native.png"),
            input=model.base.core.parent.whole.sha(OUT / "chimney-blind-input.json"),
            drawing=model.base.core.parent.whole.sha(OUT / "chimney-drawing.json"),
            nativeMetresPerPixel=g,
            beforeAdjoining=len(old_d.get("adjoiningRidges", [])),
            automaticAdjoining=len(automatic),
            farSide=matches,
        ),
    )
    print("Chimney", matches, "automatic", len(automatic), flush=True)


def fresh_context():
    reg = data.rows()
    bytile = {}
    for r in reg:
        bytile.setdefault(r["spatialGroup"], []).append(r)
    draws = {r["id"]: r for r in old.corpus.records(OUT / "fresh/drawings.jsonl")}
    proposals = []
    checks = []
    for tile, rows in bytile.items():
        survey = data.data.native.source.survey(tile)
        for r in rows:
            context = source_context(r, survey)
            if not context:
                continue
            im, s, adj, shift, window = context
            adj = independent_context(adj, window)
            d = draws[r["id"]]
            outputs = model.find(
                im, model.footprint(s), d["g"], shift_lines(d["after"], shift), adj
            )
            proposals.append(
                dict(
                    id=r["id"],
                    tile=tile,
                    window=window,
                    neighbours=[a["id"] for a in adj],
                    lines=outputs,
                )
            )
            for a in adj:
                checks.append(
                    (
                        dict(
                            r, id=a["id"], pixelOrigin=(np.array(r["pixelOrigin"]) + shift).tolist()
                        ),
                        r["id"],
                    )
                )
    old.corpus.jsonl(OUT / "fresh-context.jsonl", proposals)
    frozen = model.base.core.parent.whole.sha(OUT / "fresh-context.jsonl")
    results = []
    expected = 0
    missed = 0
    false = 0
    covered = 0.0
    marked = 0.0
    source_ids = set()
    lookup = {v["id"]: v for v in proposals}
    for r, src in checks:
        refs = data.prior.base.previous.previous.survey_refs([r, dict(r, id=src)])
        g = r["metresPerPixel"]
        source = [np.array(q["points"]) * g for q in refs[src][1] if q["kind"] == "ridge"]
        far = [np.array(q["points"]) * g for q in refs[r["id"]][1] if q["kind"] == "ridge"]
        eligible = []
        for target in far:
            if len(target) != 2 or np.linalg.norm(target[1] - target[0]) < 2.0:
                continue
            joins = False
            for seed in source:
                if len(seed) != 2 or np.linalg.norm(seed[1] - seed[0]) < 3.0:
                    continue
                for s_axis in (seed, seed[::-1]):
                    for t_axis in (target, target[::-1]):
                        good_angle = (
                            model.base.unit(s_axis[1] - s_axis[0])
                            @ model.base.unit(t_axis[1] - t_axis[0])
                            > 0.985
                        )
                        if good_angle and np.linalg.norm(s_axis[1] - t_axis[0]) <= 0.65:
                            joins = True
            if joins:
                eligible.append(target.tolist())
        outputs = [q for q in lookup[src]["lines"] if q["component"] == r["id"]]
        paths = [(np.array(q["points"]) * g).tolist() for q in outputs]
        stats = measure(eligible, paths)
        expected += len(eligible)
        missed += len(eligible) - len(stats["matches"])
        false += len(paths) - len(stats["matches"])
        covered += stats["coveredM"]
        marked += stats["markedM"]
        if eligible:
            source_ids.add(src)
        for q in outputs:
            axis = np.array(q["points"]) * g
            hit = fit.matching(axis, far)
            results.append(
                dict(
                    source=src,
                    neighbour=r["id"],
                    axisMatched=hit is not None,
                    endpointErrorM=None
                    if hit is None
                    else float(np.linalg.norm(hit[1][1] - axis[1])),
                )
            )
    old.corpus.save(
        OUT / "fresh-context-check.json",
        dict(
            roofsWithAdjoiningOutlines=len(proposals),
            candidateNeighbours=len(checks),
            roofsWithSurveyedContinuations=len(source_ids),
            eligibleContinuations=expected,
            markedM=marked,
            missed=missed,
            false=false,
            coveredM=covered,
            emitted=len(results),
            checks=results,
            drawings=frozen,
        ),
    )
    print("Fresh adjoining roofs", len(proposals), "drawn", results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("focus", "grade", "fresh"))
    {"focus": focus, "grade": grade_focus, "fresh": fresh_context}[p.parse_args().stage]()
