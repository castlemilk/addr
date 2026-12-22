"""Check the single-photo policy on independent, partial native Vicmap traces."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_cover_registration, roof_form_router
from .. import wing_valley_spans as model
from ..roof_terrace_evidence import RoofImage
from . import mooroolbark_vicmap_corpus as vicmap
from .calibrate_wing_valley_spans import weights
from .fit_wing_valley_fusion import session
from .roof_cover_drawings import pitched_input
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import reference_pairs
from .train_vicmap_long_folds import enrollment, local_marks
from .train_wing_valley_spans import WORK
from .valley_span_metrics import measure


def trial(job):
    role, r, policies = job
    cv2.setNumThreads(1)
    chip = vicmap.WORK / "chips" / (r["id"] + ".png")
    if digest(chip) != r["chipSha256"]:
        raise ValueError("Changed calibration photograph")
    with Image.open(chip) as im:
        photo = im.convert("RGB")
    g = r["g"]
    roof = Polygon(r["rings"][0], r["rings"][1:])
    source = dict(g=g, photo=r["chipSha256"], ring=r["rings"][0], holes=r["rings"][1:])
    optics = dict(image=photo, views=[], origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            photo, roof, g, pitched_input(source, photo, roof), optics=optics
        )

    base = roof_form_router.draw(
        photo,
        roof,
        g,
        pitched,
        optics=optics,
        source_photo=source["photo"],
        include_wing_spans=False,
    )
    with np.load(WORK / "fusion.npz", allow_pickle=False) as f:
        found = model.prepare(
            base, roof, g, [RoofImage(photo, roof, g)], weights(), session(), dict(f)
        )
    labels = local_marks(role, r)
    gold = np.asarray([v["points"] for v in labels]).reshape(-1, 2, 2) * g
    valley = [q for q, v in zip(gold, labels, strict=True) if v["kind"] == "valley"]
    before_ids = {q["id"] for q in base["lines"] if q["kind"] == "valley"}

    def marks(graph):
        return measure(
            valley,
            [(np.array(q["points"]) * g).tolist() for q in graph["lines"] if q["kind"] == "valley"],
        )

    before = marks(base)
    results = []
    for policy in policies:
        after = base
        if found is not None:
            outline, _, offers, prior = found
            after = model.draw(base, outline, g, offers, prior, policy)
        new = marks(after)
        added = [q for q in after["lines"] if q["kind"] == "valley" and q["id"] not in before_ids]
        matches = reference_pairs(
            np.array([q["points"] for q in added]).reshape(-1, 2, 2) * g, gold
        )
        classes = [{labels[j]["kind"] for j in np.flatnonzero(m)} for m in matches]
        results.append(
            dict(
                id=r["id"],
                chip=r["chipSha256"],
                role=role,
                marked=len(valley),
                drawn=len(added),
                recovered=len(set(new["matches"]) - set(before["matches"])),
                lost=len(set(before["matches"]) - set(new["matches"])),
                contradicted=sum(bool(k) and "valley" not in k for k in classes),
                unverified=sum(not k for k in classes),
            )
        )
    return results


def run():
    card = read(WORK / "selected.json")
    roles = enrollment()
    # enrollment checks ids, chip bytes, map cells and native tiles between all roles.
    rows = [(role, r) for name in ("fit", "earlier", "tune", "check") for role, r in roles[name]]
    proposed = card.get("nativeCalibration", {}).get("proposed", card["policy"]["single"]).copy()
    # Choose the smallest increase that resolves known role conflicts on development chips.
    # Unmarked strokes in these partial traces provide no positive or negative label.
    cuts = sorted(
        {
            proposed["add"],
            *(float(v) for v in np.arange(0.35, 0.86, 0.025).round(3) if v > proposed["add"]),
            2.0,
        }
    )
    # A single native capture supplies no independent evidence to withdraw a drawn
    # branch. The local annotations are partial and cannot certify its absence.
    options = [{**proposed, "add": t, "withdraw": 0.0} for t in cuts]
    options.append(dict(add=2.0, pair=2.0, withdraw=0.0))
    with ProcessPoolExecutor(5) as pool:
        per_roof = list(pool.map(trial, [(role, r, options) for role, r in rows], chunksize=2))
    groups = list(zip(*per_roof, strict=True))

    def failure(q):
        return q["lost"] or q["contradicted"]

    # All 28 native chips calibrate transfer to single photos. The reported local human
    # roofs and stepped-roof benchmark are reserved for the subsequent frozen replay.
    choice = next(i for i, s in enumerate(groups) if not any(failure(q) for q in s))
    current, verified, checks = options[choice], groups[choice], groups[0]
    if any(q["lost"] or q["contradicted"] for q in verified):
        raise ValueError("Native guard could not retain its marked valleys")
    card["policy"]["single"] = current
    card["nativeCalibration"] = dict(
        proposed=proposed,
        selected=current,
        roofs=len(rows),
        rows=verified,
        precheck=checks,
        role="Local calibration only",
        thresholds=cuts,
    )
    write(WORK / "selected.json", card)
    print(
        "Native partial traces",
        current,
        {
            k: sum(q[k] for q in verified)
            for k in ("marked", "recovered", "lost", "drawn", "contradicted", "unverified")
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
