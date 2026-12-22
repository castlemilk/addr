"""Check independent native marks and additional two-photo controls with the locked weights."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import colour_edge_junctions as model
from .. import roof_cover_registration, roof_form_router
from .. import wing_valley_spans as wings
from ..roof_terrace_evidence import RoofImage
from . import calibrate_wing_junction_choice as cal
from . import mooroolbark_vicmap_corpus as vicmap
from .roof_cover_drawings import pitched_input
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_colour_edge_junctions import OUT, WORK
from .train_intersecting_pitches import splits
from .train_vicmap_long_folds import enrollment, local_marks
from .valley_span_metrics import measure


def roster():
    groups = splits()
    used = {r["id"] for r in cal.rows()} | {r["id"] for r in read(WORK / "roster.json")}
    test = {r["id"] for s in ("test", "human-evaluation") for r in groups[s]}
    eligible = [
        r for r in groups["calibration"] if r.get("registeredPhoto") and r["id"] not in used
    ]

    # Select on photographed eave shape and a fixed ID hash before reading fold labels.
    def stepped(r):
        ring = r["eave"]
        _, _, reflex, _, _ = model.geometry(
            Polygon(ring["ring"], ring["holes"]).simplify(0.25 / r["metresPerPixel"])
        )
        return reflex.any()

    eligible = sorted(
        (r for r in eligible if stepped(r)),
        key=lambda r: hashlib.sha256(("colour-edge-confirm/" + r["id"]).encode()).digest(),
    )[:64]
    local = enrollment()
    selected = list(local["tune"]) + list(local["check"])
    if any(r["id"] in used | test for _, r in selected) or any(
        r["id"] in test for r in eligible
    ):
        raise ValueError("Reserve contains a fitting or scored roof")
    return eligible, selected


def draw(job):
    kind, row = job
    cv2.setNumThreads(1)
    if kind == "vicmap":
        path = vicmap.WORK / "chips" / (row["id"] + ".png")
        if digest(path) != row["chipSha256"]:
            raise ValueError("Native photo changed")
        with Image.open(path) as im:
            im = im.convert("RGB")
        roof, g = Polygon(row["rings"][0], row["rings"][1:]), row["g"]
        views = [RoofImage(im, roof, g)]
        optics = dict(image=im, views=[], origin=(0, 0), factor=1)
        source = dict(g=g, photo=row["chipSha256"], ring=row["rings"][0], holes=row["rings"][1:])
    else:
        roof, g, im, optics, views = photographed(row)
        source = dict(g=g, photo=row["image"]["sha256"], **row["eave"])

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, pitched_input(source, im, roof), optics=optics
        )

    base = roof_form_router.draw(im, roof, g, pitched, optics=optics, source_photo=source["photo"])
    before = after = base
    inp = wings.observe(base, roof, g, views, wings.registered()[1], wings.field_models()[0])
    if inp is not None:
        before, legacy, candidates = model.earlier(base, inp, g, views)
        card, forest = model.registered()
        setting = card["policy"]["single" if len(views) == 1 else "multiple"]
        prop = (
            dict(offers=[])
            if setting.get("preservePrevious")
            else model.proposals(base, before, legacy, candidates, inp[0], g, views, forest)
        )
        after = model.finish(base, before, legacy, inp[0], g, views, prop, card, forest)
    return dict(
        id=row["id"],
        kind=kind,
        photo=source["photo"],
        g=g,
        before=[q["points"] for q in model.branches(before).values()],
        after=[q["points"] for q in model.branches(after).values()],
    )


def main():
    survey, native = roster()
    jobs = [
        ("swiss", {k: r[k] for k in ("id", "image", "registeredPhoto", "eave", "metresPerPixel")})
        for r in survey
    ]
    jobs += [("vicmap", {k: r[k] for k in ("id", "chipSha256", "rings", "g")}) for _, r in native]
    with ProcessPoolExecutor(6) as pool:
        pred = list(pool.map(draw, jobs, chunksize=2))
    file = WORK / "reserved-drawings.json"
    write(file, pred)
    source = {r["id"]: r["internalLines"] for r in survey}
    source.update({r["id"]: local_marks(role, r) for role, r in native})
    report = {}
    for group in ("swiss", "vicmap"):
        cases = [r for r in read(file) if r["kind"] == group]
        stats = {}
        for arm in ("before", "after"):
            counts = np.zeros(5)
            for r in cases:
                marks = source[r["id"]]
                g = r["g"]
                truth = (
                    np.array([q["points"] for q in marks if q["kind"] == "valley"]).reshape(
                        -1, 2, 2
                    )
                    * g
                )
                wrong = (
                    np.array([q["points"] for q in marks if q["kind"] != "valley"]).reshape(
                        -1, 2, 2
                    )
                    * g
                )
                lines = np.array(r[arm]).reshape(-1, 2, 2) * g
                m = measure(truth.tolist(), lines.tolist())
                misses = len(truth) - len(m["matches"])
                false = (
                    len(lines) - len(m["matches"])
                    if group == "swiss"
                    else np.sum(
                        reference_pairs(lines, wrong).any(1) & ~reference_pairs(lines, truth).any(1)
                    )
                )
                counts += np.array([len(truth), misses, false, m["coveredM"], m["markedM"]])
            stats[arm] = dict(
                zip(
                    ("marks", "misses", "confirmedFalse", "coveredM", "markedM"),
                    counts.round(3).tolist(),
                    strict=True,
                )
            )
        report[group] = dict(roofs=len(cases), **stats)
    write(
        OUT / "additional-checks.json",
        dict(
            policy=digest(model.MODEL.with_suffix(".json")),
            predictions=digest(file),
            groups=report,
            buildings=[r["id"] for r in pred],
        ),
    )
    print(report, flush=True)


if __name__ == "__main__":
    main()
