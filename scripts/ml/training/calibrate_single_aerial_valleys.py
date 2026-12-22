"""Calibrate action on one aerial using separate, partial native Vicmap annotations."""

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import aerial_valley_roles as model
from .. import roof_cover_registration, roof_form_router
from ..roof_terrace_evidence import RoofImage
from . import mooroolbark_vicmap_corpus as vicmap
from .calibrate_aerial_valley_roles import weights
from .roof_cover_drawings import pitched_input
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import reference_pairs
from .train_aerial_valley_roles import WORK
from .train_intersecting_pitches import splits
from .train_vicmap_long_folds import enrollment, local_marks


def observations(role, row, card):
    photo = vicmap.WORK / "chips" / (row["id"] + ".png")
    if digest(photo) != row["chipSha256"]:
        raise ValueError("The native calibration photo changed")
    roof = Polygon(row["rings"][0], row["rings"][1:])
    g = row["g"]
    with Image.open(photo) as im:
        image = im.convert("RGB")
    view = RoofImage(image, roof, g)
    scene = model.context(roof, g, [view])
    annotations = local_marks(role, row)
    marks = [q for q in annotations if q["kind"] in ("none", "valley")]
    opts = dict(image=image, views=[], origin=(0, 0), factor=1)
    source = dict(g=g, photo=row["chipSha256"], ring=row["rings"][0], holes=row["rings"][1:])

    def parent():
        return roof_cover_registration.resolve(
            image, roof, g, pitched_input(source, image, roof), optics=opts
        )

    graph = roof_form_router.draw(
        image,
        roof,
        g,
        parent,
        optics=opts,
        source_photo=source["photo"],
        include_valley_roles=False,
    )
    rule = {k: v for k, v in card["policy"].items() if not k.startswith("singleView")}
    after = model.apply(
        graph, model.prepare(graph, roof, g, [view], weights()), g, rule, card["weights"]
    )
    ids = {
        q["line"]
        for q in after.get("aerialValleyRoles", {}).get("changes", [])
        if q["action"] == "add"
    }
    offers = np.array([q["points"] for q in after["lines"] if q["id"] in ids]) * g
    labels = np.array([q["points"] for q in annotations]) * g
    pairs = reference_pairs(offers, labels)
    candidates = [
        sorted({annotations[j]["kind"] for j in np.flatnonzero(match)}) for match in pairs
    ]
    if not marks:
        return dict(id=row["id"], marks=[], candidates=candidates, chip=digest(photo))
    correct = np.array([q["points"] for q in marks]) * g
    axis = model.evidence.units(correct[:, 1] - correct[:, 0])
    normal = axis[:, ::-1] * [-1, 1]
    # Estimate sensitivity to a one-pixel displacement and one short/long endpoint.
    variants = [correct, correct + g * normal[:, None], correct - g * normal[:, None]]
    for end in (0, 1):
        for sign in (-1, 1):
            altered = correct.copy()
            altered[:, end] += sign * min(0.30, 2 * g) * axis
            variants.append(altered)
    paths = np.concatenate(variants)
    scores = model.estimates(model.features(scene, paths, [view], g), weights())[:, 0]
    observed = model.supported_spans(paths, scene[2])
    match = reference_pairs(paths, correct)[
        np.arange(len(paths)), np.tile(np.arange(len(marks)), len(variants))
    ]
    qualifying = np.where(match & (observed < 0.30), scores, 1.01).reshape(len(variants), -1)
    return dict(
        id=row["id"],
        chip=digest(photo),
        candidates=candidates,
        marks=[
            dict(
                role=q["kind"],
                lowest=float(qualifying[:, j].min()),
                original=float(qualifying[0, j]),
            )
            for j, q in enumerate(marks)
        ],
    )


def totals(rows, cut):
    marks = [q for r in rows for q in r["marks"]]
    candidates = [kinds for r in rows for kinds in r["candidates"]]
    return dict(
        roofs=len(rows),
        addedProposals=len(candidates),
        verifiedAdditions=sum(c == ["valley"] for c in candidates),
        contradictedAdditions=sum(bool(c) and "valley" not in c for c in candidates),
        valleys=sum(q["role"] == "valley" for q in marks),
        explicitNonfolds=sum(q["role"] == "none" for q in marks),
        valleysAtRisk=sum(q["role"] == "valley" and q["lowest"] < cut for q in marks),
        nonfoldsWithheld=sum(q["role"] == "none" and q["original"] < cut for q in marks),
    )


def run():
    cv2.setNumThreads(1)
    card = read(WORK / "selected.json")
    global_cut = card["policy"]["review"]
    roles = enrollment()
    test = splits()["human-evaluation"]
    human_ids = {r["id"] for r in test}
    for _, row in roles["human"]:
        if row["id"] not in human_ids:
            raise ValueError("The spatial exclusion no longer matches the local benchmark")
    dev = [
        observations(role, r, card) for key in ("fit", "earlier", "tune") for role, r in roles[key]
    ]
    # Assert geographic and source-chip separation in enrollment before reading marks.
    cuts = np.unique(np.r_[np.arange(0, global_cut, 0.01), global_cut])
    scores = [(float(c), totals(dev, c)) for c in cuts]
    safe = [(c, s) for c, s in scores if s["valleysAtRisk"] == 0]
    # With equally effective rejection on explicit negatives, keep the most conservative cut.
    cut, _ = max(safe, key=lambda entry: (entry[1]["nonfoldsWithheld"], -entry[0]))
    checks = [observations(role, r, card) for role, r in roles["check"]]
    check = totals(checks, cut)
    card["policy"]["singleViewReview"] = 0.0 if check["valleysAtRisk"] else cut
    card["policy"]["singleViewAdd"] = (
        card["policy"]["add"]
        if check["verifiedAdditions"] and not check["contradictedAdditions"]
        else 1.01
    )
    card["nativeCalibration"] = dict(
        source="Partial native Vicmap AI-assisted traces",
        development=totals(dev, cut),
        previous=totals(dev, global_cut),
        check=totals(checks, cut),
        previousCheck=totals(checks, global_cut),
        previousCut=global_cut,
        candidateCut=cut,
        singleViewCut=card["policy"]["singleViewReview"],
        singleViewAdd=card["policy"]["singleViewAdd"],
        chips={r["id"]: r["chip"] for r in dev + checks},
    )
    write(WORK / "selected.json", card)
    print({k: v for k, v in card["nativeCalibration"].items() if k != "chips"}, flush=True)


if __name__ == "__main__":
    run()
