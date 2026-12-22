"""Freeze automatic v33.2/v34 drawings before opening survey heights or signed edits."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon

from .. import valley_endpoint_policy as policy
from .. import valley_endpoint_release as release
from ..scene_training import atomic_json
from . import audit_roof_face_candidates as human
from . import train_valley_endpoint_field as train
from . import valley_endpoint_batch as batch
from . import valley_endpoint_roster as source
from .prepare_parallel_folds import compressed, saved

OUT = source.OUT
old = train.previous.trial
V = (train.BEFORE, "v34.1")
DRAW = OUT / "drawings.json.gz"
SEAL = OUT / "drawing-seal.json"


@cache
def feature_key():
    return "-".join(
        train.dev.digest(p)[:12]
        for p in (
            release.__file__,
            release.routes.__file__,
            train.model.__file__,
            train.model.WEIGHTS,
            release.ROUTES,
        )
    )


@cache
def heads():
    with (
        np.load(train.model.WEIGHTS, allow_pickle=False) as e,
        np.load(release.ROUTES, allow_pickle=False) as r,
    ):
        return dict(e), dict(r)


def options(uid, im, roof, g, base, key):
    path = source.WORK / "options" / feature_key() / (uid + "-" + key[:16] + ".json.gz")
    if path.exists():
        return saved(path)
    opts = release.options(im, roof, g, base, *heads())
    compressed(path, opts)
    return opts


def assemble(job, prep=False):
    panel, tile, _ = job
    block = []
    if not prep:
        cfg, gate = policy.registered()
    for uid, im, roof, g, metadata in batch.inputs(job):
        if roof is None:
            if not prep:
                block.append(
                    dict(
                        id=uid,
                        panel=panel,
                        tile=tile,
                        **metadata,
                        status="outline or original image needs review",
                    )
                )
            continue
        base, key = batch.previous(uid, im, roof, g)
        opts = options(uid, im, roof, g, base, key)
        if prep:
            continue
        after, best = policy.draw(base, roof, g, opts, gate, cfg["rules"])
        if [(q["kind"], q["points"]) for q in after["lines"] if q["kind"] != "valley"] != [
            (q["kind"], q["points"]) for q in base["lines"] if q["kind"] != "valley"
        ] or after["apexes"] != base["apexes"]:
            raise ValueError("A different feature changed")
        if abs(
            sum(f["areaM2"] for f in after["roofFaces"])
            - sum(f["areaM2"] for f in base["roofFaces"])
        ) > max(0.2, 0.002 * roof.area * g * g):
            raise ValueError("Partition area changed")

        def compact(graph):
            return {k: graph[k] for k in ("lines", "roofFaces", "apexes")}

        block.append(
            dict(
                id=uid,
                panel=panel,
                tile=tile,
                g=g,
                input=key,
                **metadata,
                status="drawn",
                candidates=len(opts),
                ranked=best if panel != "mapped" else best[:3],
                **{V[0]: compact(base), V[1]: compact(after)},
            )
        )
    return block


def warm(job):
    assemble(job, True)
    print(job[0], job[1], flush=True)


def identity():
    return dict(
        model=train.dev.digest(policy.CARD),
        endpoints=train.dev.digest(train.model.CARD),
        prior=train.model.parent.registered(),
        source={a: [train.dev.digest(p) for p in source.files(a)[1:]] for a in source.AREAS},
        options=feature_key(),
        calibration=train.dev.digest(OUT / "calibration.json"),
    )


def confirm_rosters(rows):
    fresh = [r["id"] for r in rows if r["panel"] in source.AREAS]
    ids = set(fresh)
    prior = (
        {uid for _, city, uid in old.drawings() if city == "Bern"}
        | set(train.previous.draws())
        | set(train.previous.last.draws())
    )
    prior.update(
        uid
        for group in old.old.read(train.previous.OUT / "polarity-test-ids.json")["tiles"].values()
        for uid in group
    )
    for p in (old.OUT / "training.json", old.prior.OUT / "training.json"):
        prior.update(
            uid
            for part in old.old.read(p)["roster"].values()
            for city, uid in part
            if city == "Bern"
        )
    h = old.old.read(OUT / "calibration.json")
    prior.update(h["trainRoofs"] + h["validationRoofs"])
    prior.update(old.old.read(OUT / "training.json")["trainRoofs"])
    if ids != source.roster() or len(ids) != len(fresh) or ids & prior:
        raise ValueError("Missing or previously seen survey roofs")
    signed = {r["id"] for r in rows if r["panel"] == "human"}
    if signed != {uid for panel, city, uid in old.drawings() if panel == "human"}:
        raise ValueError("Signed roof roster differs")


def seal(panel, workers):
    ismap = panel == "mapped"
    draw = OUT / "mapped-drawings.json.gz" if ismap else DRAW
    sealfile = OUT / "mapped-seal.json" if ismap else SEAL
    if sealfile.exists():
        if old.old.read(sealfile) != {**identity(), "drawings": train.dev.digest(draw)}:
            raise ValueError("Frozen model or source differs")
        return
    with ProcessPoolExecutor(workers, initializer=train.dev.init) as ex:
        block = [r for b in ex.map(assemble, batch.jobs(panel)) for r in b]
    if ismap:
        ids = {(q["tile"], q["id"], q["pfi"]) for q in block}
        expected = {
            (scene, uid, pfi)
            for scene, targets in batch.suburb.inputs()
            for uid, addr, pfi in targets
        }
        if len(ids) != len(block) or ids != expected:
            raise ValueError("Missing mapped property")
    else:
        confirm_rosters(block)
    compressed(draw, block)
    atomic_json(sealfile, {**identity(), "drawings": train.dev.digest(draw)})
    print("Sealed", len(block), panel, flush=True)


@cache
def draws():
    if old.old.read(SEAL) != {**identity(), "drawings": train.dev.digest(DRAW)}:
        raise ValueError("Paired drawing or settings changed")
    return {(r["panel"], r["id"]): r for r in saved(DRAW)}


def metrics(r, roof, truth, complete, grid=None, edits=None):
    g = r["g"]
    out = dict(id=r["id"], panel=r["panel"], tile=r["tile"], candidates=r["candidates"])
    for v in V:
        graph = r[v]
        lines = old.first.measure_folds(truth, graph, g, complete)["valley"]
        faces = old.first.ref_faces(graph)
        if edits is None:
            f = old.first.face_score(grid, faces, g)
        else:
            hm = old.first.face_agreement(
                edits,
                scale(roof, xfact=g, yfact=g, origin=(0, 0)),
                [scale(p, xfact=g, yfact=g, origin=(0, 0)) for p in faces],
            )
            f = dict(
                marked=hm["closed_regions"],
                matched=hm["matched_at_half_overlap"],
                drawn=len(faces),
                extra=None,
            )
        pred = [q for q in graph["lines"] if q["kind"] == "valley"]
        matches = old.compare("valley", truth["valley"], pred, g)
        tip_errors = []
        for i, j in matches:
            reference = np.asarray(truth["valley"][i]) * g
            line = np.asarray(pred[j]["points"]) * g
            tip_errors.append(
                float(min(np.linalg.norm(reference - p, axis=1).max() for p in (line, line[::-1])))
            )
        out[v] = dict(
            valley=lines,
            faces=f,
            matches=[i for i, _ in matches],
            twoFaceValleys=sum(len(q["faces"]) >= 2 for q in pred),
            endsWithinHalfMetre=sum(d <= 0.50 for d in tip_errors),
        )
    missing = [q for i, q in enumerate(truth["valley"]) if i not in out[V[1]]["matches"]]
    out["missedWithProposedRoute"] = len(old.compare("valley", missing, r["ranked"], g))
    current = {r["id"]: r for r in r[V[0]]["lines"]}
    updated = {r["id"]: r for r in r[V[1]]["lines"]}
    out["added"] = [p for k, p in updated.items() if k not in current]
    out["removed"] = [p for k, p in current.items() if k not in updated]
    return out


def grade(job):
    panel, tile, _ = job
    allrows = draws()
    out = []
    if panel == "human":
        checked = {
            obj["id"]: complete
            for _, _, obj, _, complete, _ in old.old.human.human_cases(Path("data"))
        }
        for uid, im, roof, g, truth in human.references(("human", "Mooroolbark", "")):
            row = allrows[panel, uid]
            if row["input"] != batch.fingerprint(im, roof, g):
                raise ValueError("Local source changed")
            marks = [(np.array(q) * g, k) for k in ("ridge", "hip", "valley") for q in truth[k]]
            out.append(metrics(row, roof, truth, checked[uid], edits=marks))
    else:
        folder, manifest, shapes = source.files(panel)
        registered = {q["id"]: q for q in saved(shapes)[tile]}
        spec = old.old.read(manifest)["tiles"][tile]
        for uid, im, roof, g, shift, tri in old.prior.data.labels.crests.registered_roofs(
            folder, tile, spec
        ):
            if (panel, uid) not in allrows:
                continue
            row = allrows[panel, uid]
            shape = registered[uid]
            frozen = Polygon(shape["ring"], shape["holes"])
            # A repeated closing coordinate changes WKB even on exactly the same survey outline.
            # Grade on the precise polygon used by both models and verify the unmodified source pixels.
            if (
                row["tile"] != tile
                or g != shape["g"]
                or not roof.equals(frozen)
                or roof.hausdorff_distance(frozen) > 1e-9
                or row["input"] != batch.fingerprint(im, frozen, g)
            ):
                raise ValueError("Swiss source changed")
            out.append(
                metrics(
                    row,
                    frozen,
                    old.prior.data.labels.swiss_lines(tri, g, shift),
                    True,
                    grid=old.first.reference_grid(im, frozen, g, shift, tri),
                )
            )
    return out


def summary(rows, v):
    return dict(
        roofs=len(rows),
        valleyRoofs=sum(r[v]["valley"]["marked"] > 0 for r in rows),
        **{
            k: round(sum(r[v]["valley"][k] for r in rows), 4)
            for k in (
                "marked",
                "matched",
                "drawn",
                "missed",
                "contradicted",
                "unconfirmed",
                "markedM",
                "coveredM",
            )
        },
        correctFaces=sum(r[v]["faces"]["matched"] for r in rows),
        referenceFaces=sum(r[v]["faces"]["marked"] for r in rows),
        drawnFaces=sum(r[v]["faces"]["drawn"] for r in rows),
        twoFaceValleys=sum(r[v]["twoFaceValleys"] for r in rows),
    )


def report(workers):
    frozen = draws()
    with ProcessPoolExecutor(workers, initializer=train.dev.init) as pool:
        rows = [r for b in pool.map(grade, batch.jobs("test")) for r in b]
    if len(rows) != len(frozen) or set(frozen) != {(r["panel"], r["id"]) for r in rows}:
        raise ValueError("Missing grade")
    panels = {}
    for name, subset in [
        ("Mooroolbark", [r for r in rows if r["panel"] == "human"]),
        ("fresh Swiss", [r for r in rows if r["panel"] != "human"]),
        *((a, [r for r in rows if r["panel"] == a]) for a in source.AREAS),
    ]:
        panels[name] = {v: summary(subset, v) for v in V}
        panels[name]["changedRoofs"] = sum(bool(r["added"] or r["removed"]) for r in subset)
        panels[name]["gainedValleys"] = sum(
            len(set(r[V[1]]["matches"]) - set(r[V[0]]["matches"])) for r in subset
        )
        panels[name]["lostValleys"] = sum(
            len(set(r[V[0]]["matches"]) - set(r[V[1]]["matches"])) for r in subset
        )
    compressed(OUT / "per-roof.json.gz", rows)
    atomic_json(OUT / "results.json", dict(seal=train.dev.digest(SEAL), panels=panels))
    with (OUT / "per-roof.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "panel",
                "roof",
                "version",
                "marked_valleys",
                "missed",
                "false",
                "unconfirmed",
                "covered_m",
                "marked_m",
                "correct_faces",
                "reference_faces",
                "valleys_bounding_two_faces",
            ]
        )
        for r in rows:
            for v in V:
                z = r[v]
                valley = z["valley"]
                writer.writerow(
                    [
                        r["panel"],
                        r["id"],
                        v,
                        valley["marked"],
                        valley["missed"],
                        valley["contradicted"],
                        valley["unconfirmed"],
                        valley["coveredM"],
                        valley["markedM"],
                        z["faces"]["matched"],
                        z["faces"]["marked"],
                        z["twoFaceValleys"],
                    ]
                )
    print(panels, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("warm", "seal", "grade"))
    parser.add_argument("panel", choices=("test", "mapped"))
    parser.add_argument("--workers", type=int, default=7)
    a = parser.parse_args()
    if a.stage == "warm":
        with ProcessPoolExecutor(a.workers, initializer=train.dev.init) as ex:
            list(ex.map(warm, batch.jobs(a.panel)))
    elif a.stage == "seal":
        seal(a.panel, a.workers)
    else:
        report(a.workers)
