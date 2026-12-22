"""Compare the single-plane cover decision with the frozen automatic roof-line benchmark."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import union_all
from shapely.geometry import Polygon

from .. import canopy_roof_ends as previous
from .. import roof_cover_optics
from .. import roof_end_surfaces as model
from . import evaluate_canopy_roof_ends as benchmark

OUT = Path("docs/mooroolbark-residential/single-plane-attachments")
SURVEY_GROUPS = (
    "baden",
    "burgdorf",
    "fribourg",
    "line-baden-confirm",
    "line-baden-west",
    "replay84",
    "schaffhausen",
    "stgallen",
)


def survey_plane(corners, mesh, g, answer):
    """Score the inferred image-space panel against the independent surveyed roof mesh."""
    origin = answer.get("pixelOrigin")
    if origin is None:
        # The older Thun archive records the registered eave instead of the translation.
        extent = np.min(mesh[:, :, :2] * [1 / g, -1 / g], axis=(0, 1))
        origin = np.array(Polygon(answer["ring"]).bounds[:2]) - extent
    panel = Polygon((corners - origin) * [g, -g])
    center = np.array(panel.centroid.coords[0])
    portions = []
    for tri in mesh:
        inside = Polygon(tri[:, :2]).intersection(panel)
        if inside.area < 0.001:
            continue
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        normal = normal / np.linalg.norm(normal) * np.sign(normal[2])
        z = tri[0, 2] + (tri[0, :2] - center) @ normal[:2] / normal[2]
        portions.append((inside, normal, z))
    occupied = union_all([part for part, _, _ in portions]).area
    if (
        occupied < 0.98 * panel.area
        or sum(part.area for part, _, _ in portions) > 1.02 * panel.area
    ):
        return {"surveyUsable": False}
    groups = [
        (
            union_all(
                [
                    part
                    for part, n, z in portions
                    if n @ normal >= np.cos(np.deg2rad(4)) and abs(z - level) <= 0.20
                ]
            ).area,
            float(np.rad2deg(np.arccos(np.clip(normal[2], -1, 1)))),
        )
        for _, normal, level in portions
    ]
    area, pitch = max(groups, key=lambda group: group[0])
    return dict(
        surveyUsable=True,
        onePlane=area / panel.area >= 0.95,
        dominantPlaneShare=round(area / panel.area, 3),
        dominantPitchDeg=round(pitch, 1),
    )


def paired_survey():
    from . import drainage_roof_samples as aerial
    from . import stepped_roof_samples as thun

    records, seen = [], set()
    for group in SURVEY_GROUPS:
        folder = aerial.WORK / group
        photos = thun.WORK / "confirmation" if group == "replay84" else folder
        rows = json.loads((folder / "inputs.json").read_bytes())
        answers = json.loads((photos / "answers.json").read_bytes())
        tiles = {}
        for row in rows:
            uid, g = row["id"], row["g"]
            if not row["pair"]["accepted"] or uid in seen:
                continue
            seen.add(uid)
            roof = Polygon(row["ring"], row["holes"])
            ends = list(model.projections(roof, g))
            if not ends:
                continue
            im, views = aerial.photographs(photos, row)
            optics = dict(image=im, views=views, origin=(0, 0), factor=1)
            covers = [
                p
                for p, _ in model.supported_covers(
                    roof, g, lambda data=optics: data, strict_only=True
                )
            ]
            # Only the scorer reads survey heights; inference above sees photos and eaves.
            tile = row["tile"]
            if tile not in tiles:
                roots = (
                    aerial.WORK / "sources" / group,
                    Path(".run/roof-line-field/sources") / group,
                    thun.WORK / "confirm-source",
                )
                source = next(
                    root / (tile + ".roofs.json")
                    for root in roots
                    if (root / (tile + ".roofs.json")).is_file()
                )
                tiles[tile] = dict(json.loads(source.read_bytes()))
            mesh = np.asarray(tiles[tile][uid])
            for end in ends:
                records.append(
                    dict(
                        group=group,
                        roof=uid,
                        corners=end.tolist(),
                        inferredSinglePlane=any(p.equals(Polygon(end)) for p in covers),
                        **survey_plane(end, mesh, g, answers[uid]),
                    )
                )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paired-survey.json").write_text(
        json.dumps(
            dict(roofsWithAcceptedPair=len(seen), groups=SURVEY_GROUPS, returns=records), indent=2
        )
        + "\n"
    )


def evaluate():
    counts = Counter()

    def predict(im, roof, g, base, *, optics):
        if list(model.projections(roof, g)):
            counts["roofsWithRectangularReturns"] += 1
            counts["withTwoRegisteredCaptures"] += bool(optics.get("views"))
        result = model.resolve(im, roof, g, base, optics=optics, sparse=True)
        counts["roofsWithLikelyCovers"] += bool(result.get("roofAttachments"))
        return result

    earlier = json.loads((benchmark.OUTPUT / "comparison.json").read_bytes())
    if earlier["engineSha256"] != hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest():
        raise ValueError("Earlier roof-end model has changed")
    replay = benchmark.automatic_drawings(predict)
    baseline = earlier["automatic"]
    if replay["before"] != baseline["before"] or replay["roofs"] != baseline["roofs"]:
        raise ValueError("Automatic baseline or roof roster differs")
    last_cover_trial = json.loads((OUT / "survey.json").read_bytes())
    if (
        last_cover_trial["model"] != "single-plane-attachments-v1"
        or baseline["after"] != last_cover_trial["before"]
    ):
        raise ValueError("The earlier automatic cover benchmark differs")
    report = dict(
        model=model.VERSION,
        baseline=last_cover_trial["model"],
        roofs=replay["roofs"],
        counts=dict(counts),
        before=last_cover_trial["after"],
        after=replay["after"],
        engineSha256=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest(),
        opticsSha256=hashlib.sha256(Path(roof_cover_optics.__file__).read_bytes()).hexdigest(),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v2-automatic-lines.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paired", action="store_true", help="Check paired aerial returns against survey planes"
    )
    if parser.parse_args().paired:
        paired_survey()
    else:
        evaluate()
