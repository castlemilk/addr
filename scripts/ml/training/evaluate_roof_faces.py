"""Freeze aerial-only graphs before comparing typed folds, summits and complete surface partitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from shapely import contains_xy
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from .. import roof_segment_model as model
from ..direct_valleys import roof_chip
from ..experiments.roof_benchmark.reviews import face_agreement
from ..scene_training import atomic_json
from . import roof_face_inputs as data
from .evaluate_roof_crests import score as crests
from .prepare_parallel_folds import compressed, saved

panel, old = data.panel, data.old
OUT = panel.OUT
DRAW, SEAL, REFS = (
    OUT / s for s in ("drawings.json.gz", "drawing-seal.json", "verification.json.gz")
)


def versions():
    return model.registered(
        model.CARD.read_bytes(),
        *[
            old.digest(p)
            for p in (
                model.__file__,
                model.field_model.__file__,
                model.network.__file__,
                model.layouts.__file__,
                model.field_model.WEIGHTS,
                old.model.REGISTRATION,
            )
        ],
    )


def draw(job):
    tag, region, key = job
    policy, w = versions()
    rows = []
    for uid, im, roof, g in data.images(job):
        base = data.parent(tag, region, uid, im, roof, g)
        result = model.compute(im, roof, g, base, policy, w)
        rows.append(
            dict(
                id=uid,
                panel=tag,
                region=region,
                tile=key,
                g=g,
                input=old.data.cases.data.input_hash(im, roof, g),
                v31={k: base[k] for k in ("lines", "apexes")},
                v32=result,
            )
        )
    return rows


def identity():
    return dict(
        model=old.digest(model.CARD),
        training=old.digest(OUT / "training.json"),
        parent=old.digest(old.SEAL),
        nz=old.digest(panel.MANIFEST),
        footprints=old.digest(panel.SHAPES),
        swissIds=old.digest(panel.SWISS_IDS),
        panel=old.digest(panel.BERN),
        calibration=old.digest(OUT / "calibration.json"),
    )


def seal(workers):
    versions()
    if SEAL.exists():
        drawings()
        return
    if panel.LATE.exists() or REFS.exists():
        raise ValueError("Fresh verification opened before diagrams were frozen")
    fit = old.read(OUT / "training.json")
    used = set(map(tuple, fit["training"] + fit["validation"]))
    fresh = {
        ("Bern", uid) for ids in old.read(panel.SWISS_IDS)["tiles"].values() for uid in ids
    } | {("Christchurch", uid) for uid in panel.roster()[1]}
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for group in ex.map(draw, data.jobs()) for r in group]
    ids = {(r["region"], r["id"]) for r in rows}
    if (
        ids & used
        or len(ids) != len(rows)
        or {(r["region"], r["id"]) for r in rows if r["panel"] == "fresh"} != fresh
    ):
        raise ValueError("A roof was reused or omitted")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": old.digest(DRAW)})
    print("Frozen", len(rows), "roof pairs including", len(fresh), "new roofs", flush=True)


@cache
def drawings():
    if old.read(SEAL) != {**identity(), "drawings": old.digest(DRAW)}:
        raise ValueError("Model, imagery, or stored prediction identity changed")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


def baseline_faces(roof, graph, g):
    # Give v31 the regions implied by its lines, including nearly coincident tips
    # and ends within 0.5 metres of an eave.
    tips = []
    lines = []
    for r in graph["lines"]:
        q = np.asarray(r["points"]).copy()
        for j in (0, 1):
            pt = Point(q[j])
            nearest = nearest_points(pt, roof.boundary)[1]
            dist = pt.distance(nearest) * g
            if dist <= 0.5:
                loc = np.asarray(nearest.coords[0])
                direction = model.network.unit(loc - q[1 - j])
                q[j] = loc + (0.02 / g) * direction
            else:
                close = [p for p in tips if np.linalg.norm(q[j] - p) * g <= 0.25]
                if close:
                    q[j] = min(close, key=lambda p: np.linalg.norm(q[j] - p))
                tips.append(q[j].copy())
        if np.linalg.norm(q[1] - q[0]) * g > 0.02:
            lines.append(LineString(q))
    return model.partition(roof, lines, g, 0.85)


def measure_folds(refs, graph, g, complete, judge=None):
    scores = crests(refs, graph["lines"], graph["apexes"], g, complete, judge)
    lines = [p for p in graph["lines"] if p["kind"] == "valley"]
    truth = [(k, (np.asarray(p) * g).tolist()) for k in model.KINDS for p in refs[k]]
    valley = old.human.compare(
        truth, [(np.asarray(p["points"]) * g).tolist() for p in lines], complete
    )
    if judge:
        pred = [p["points"] for p in lines]
        matches = old.human.line_match_pairs(
            [(np.asarray(p) * g).tolist() for p in refs["valley"]],
            [(np.asarray(p) * g).tolist() for p in pred],
        )
        used = {j for _, j in matches}
        ex = [p for j, p in enumerate(pred) if j not in used]
        labs = judge(ex) if ex else np.array([])
        valley["confirmedFalsePositives"] = int(((labs >= 0) & (labs != 3)).sum())
        valley["unresolved"] = len(ex) - valley["confirmedFalsePositives"]
    scores["valley"] = dict(
        marked=valley["marked"],
        matched=valley["matched"],
        missed=valley["missed"],
        drawn=len(lines),
        contradicted=valley["confirmedFalsePositives"],
        unconfirmed=valley["unresolved"],
        markedM=valley["markedM"],
        coveredM=valley["matchedM"],
    )
    if "apex" in scores:
        s = scores["apex"]
        scores["apex"] = dict(
            marked=s["marked"],
            matched=s["matched"],
            missed=s["missed"],
            drawn=s["drawn"],
            contradicted=s["unmatched"] if complete else None,
            unconfirmed=0 if complete else s["unmatched"],
        )
    for k in model.KINDS:
        scores[k].pop("unmatched", None)
    return scores


def reference_grid(im, roof, g, shift, tri):
    _, origin, step = roof_chip(im, roof, g)
    size = 128
    xy = data.labels.chip_xy(origin, step, size)
    height, grad = data.labels.measured_surface(origin, step, size, g, shift, tri)
    valid = np.isfinite(height)
    ids = np.arange(size * size).reshape(size, size)
    edge = step * g * 96 / size
    links = []
    for i, (a, b) in enumerate(((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]))):
        dz = np.subtract(
            height[b], height[a], out=np.zeros_like(height[a]), where=valid[a] & valid[b]
        )
        diff = np.linalg.norm(grad[a] - grad[b], axis=-1)
        jumps = dz - 0.5 * (grad[a][..., i] + grad[b][..., i]) * edge
        same = valid[a] & valid[b] & (diff < 0.065) & (abs(jumps) < 0.15)
        links.append(np.stack([ids[a][same], ids[b][same]]))
    pairs = np.hstack(links)
    graph = sparse.coo_matrix(
        (np.ones(pairs.shape[1], bool), tuple(pairs)), shape=(size * size,) * 2
    )
    _, regions = sparse.csgraph.connected_components(graph, directed=False)
    labels = regions.reshape(size, size)
    vals, counts = np.unique(labels[valid], return_counts=True)
    keep = vals[counts * edge**2 >= 2.0]
    index = np.full(size * size, -1, int)
    index[keep] = np.arange(len(keep))
    return xy, valid, index[labels], len(keep), edge


def face_score(grid, faces, g):
    xy, valid, truth, total, edge = grid
    area = [p for p in faces if p.area * g * g >= 2.0]
    pred = np.zeros_like(truth) - 1
    for i, p in enumerate(area):
        pred[contains_xy(p, xy[..., 0], xy[..., 1])] = i
    scored = valid
    both = scored & (truth >= 0) & (pred >= 0)
    over = np.zeros((total, len(area)))
    np.add.at(over, (truth[both], pred[both]), 1)
    sizes = np.bincount(truth[scored & (truth >= 0)], minlength=total)
    drawn = np.bincount(pred[scored & (pred >= 0)], minlength=len(area))
    iou = over / np.maximum(1, sizes[:, None] + drawn[None] - over)

    def match(t):
        ok = iou >= t
        a, b = linear_sum_assignment(iou + ok * (max(iou.shape) + 1), maximize=True)
        return [float(iou[i, j]) for i, j in zip(a, b, strict=True) if ok[i, j]]

    hits = match(0.5)
    return dict(
        marked=total,
        drawn=len(area),
        matched=len(hits),
        missed=total - len(hits),
        extra=len(area) - len(hits),
        at75=len(match(0.75)),
        allAt50=int(total > 0 and len(hits) == total == len(area)),
        iouSum=round(sum(hits), 4),
        labelledM2=round(int((truth >= 0).sum()) * edge**2, 4),
    )


def ref_faces(layer):
    return [Polygon(p["ring"], p["holes"]) for p in layer["roofFaces"]]


def row_scores(r, refs, complete, roof, judge=None, grid=None, hm=None):
    result = dict(id=r["id"], panel=r["panel"], region=r["region"])
    for v in ("v31", "v32"):
        layer = r[v]
        g = r["g"]
        scores = measure_folds(refs, layer, g, complete, judge)
        faces = baseline_faces(roof, layer, g) if v == "v31" else ref_faces(layer)
        if grid is not None:
            scores["faces"] = face_score(grid, faces, g)
        if hm:
            outline = scale(roof, xfact=g, yfact=g, origin=(0, 0))
            evidence = face_agreement(
                hm, outline, [scale(p, xfact=g, yfact=g, origin=(0, 0)) for p in faces]
            )
            scores["faces"] = dict(
                marked=evidence["closed_regions"],
                matched=evidence["matched_at_half_overlap"],
                missed=evidence["closed_regions"] - evidence["matched_at_half_overlap"],
                drawn=len(faces),
                checkedFraction=evidence["reference_roof_fraction"],
            )
        scores["regions"] = len(faces)
        result[v] = scores
    return result


def verify_nz(uid):
    return old.prior.first.survey.verify_fresh(uid, panel)


def scoring(job):
    tag, region, key = job
    dataset = panel if tag == "fresh" else panel.prior
    rows = []
    if tag == "human":
        for case, scene, obj, marks, checked, _im in old.human.human_cases(Path("data")):
            roof = Polygon(obj["ring"], obj.get("holes") or [])
            uid = obj["id"]
            r = drawings()[tag, region, uid]

            def conv(p, transform=scene["meters_to_pixel"]):
                return (np.c_[p, [1, 1]] @ transform).tolist()

            refs = {k: [conv(p) for kind, p in marks if kind == k] for k in model.KINDS}
            refs["apex"] = old.signed_junctions(scene, marks)
            hm = [(np.asarray(conv(p)) * r["g"], k) for k, p in marks]
            out = row_scores(r, refs, checked, roof, hm=hm)
            for v in ("v31", "v32"):
                s = out[v]["apex"]
                s["unconfirmed"] = s["drawn"] - s["matched"]
                s["contradicted"] = None
            out.update(scene=scene["id"], checked=checked, address=case.get("address", scene["id"]))
            rows.append(out)
    elif region == "Bern":
        for uid, im, roof, g, shift, tri in data.swiss(dataset, key):
            r = drawings()[tag, region, uid]
            if r["input"] != old.data.cases.data.input_hash(im, roof, g):
                raise ValueError("Wrong Swiss image")
            rows.append(
                row_scores(
                    r,
                    data.labels.swiss_lines(tri, g, shift),
                    True,
                    roof,
                    grid=reference_grid(im, roof, g, shift, tri),
                )
            )
    else:
        source = saved(REFS if tag == "fresh" else old.REFS)
        if source["flight"] != old.digest(dataset.LATE) or source["seal"] != old.digest(
            SEAL if tag == "fresh" else old.SEAL
        ):
            raise ValueError("Laser source and drawing do not match")
        ref = source["rows"][key]
        r = drawings()[tag, region, key]
        _, roof, _, vrefs, judge = old.prior.first.survey_truth(r, ref, dataset)
        refs = {**ref["refs"], "apex": None, "valley": vrefs}
        rows.append(row_scores(r, refs, False, roof, judge.classify))
    return rows


def score(workers):
    drawings()
    with ProcessPoolExecutor(workers) as ex:
        if not REFS.exists():
            compressed(
                REFS,
                dict(
                    flight=old.digest(panel.LATE),
                    seal=old.digest(SEAL),
                    rows=dict(ex.map(verify_nz, sorted(panel.roster()[1]))),
                ),
            )
        rows = [r for group in ex.map(scoring, data.jobs()) for r in group]
    compressed(OUT / "per-roof.json.gz", rows)
    summary = {}
    for tag, region in sorted({(r["panel"], r["region"]) for r in rows}):
        group = [r for r in rows if (r["panel"], r["region"]) == (tag, region)]
        cohort = dict(roofs=len(group))
        summary[tag + " " + region] = cohort
        for v in ("v31", "v32"):
            agg = {}
            for key in (*model.KINDS, "apex", "faces"):
                vals = [r[v][key] for r in group if key in r[v]]
                if vals:
                    agg[key] = {
                        k: round(sum(s[k] for s in vals), 4)
                        if all(s.get(k) is not None for s in vals)
                        else None
                        for k in vals[0]
                    }
            cohort[v] = agg
    atomic_json(OUT / "results.json", dict(seal=old.digest(SEAL), panels=summary))
    print("Measured", len(rows), "roofs", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", default=8, type=int)
    a = cli.parse_args()
    (seal if a.stage == "seal" else score)(a.workers)
