"""Build independent references from clean photographs and the later Christchurch laser flight."""

from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import pairwise

import cv2
import numpy as np
from shapely.geometry import LineString

from ..scene_training import atomic_json
from . import evaluate_gable_abutments as old
from . import gable_survey_checks as gables
from . import reserve_gable_valley_roofs as panel
from . import roof_return_judge as survey
from .prepare_parallel_folds import compressed

OBSERVATIONS = panel.OUT / "photo-observations.json"
REFERENCES = panel.OUT / "references.json.gz"
REGISTER = panel.OUT / "reference-seal.json"
geometry = gables.geometry


@cache
def observations():
    return old.bench.read(OBSERVATIONS)


def merge(candidates, g):
    keep = []
    for p in sorted(candidates, key=lambda q: -geometry.unit(np.asarray(q))[1]):
        p = np.asarray(p)
        axis, length = geometry.unit(p)
        line = LineString(p * g)
        if not any(
            abs(axis @ other_axis) >= 0.975
            and line.intersection(other.buffer(0.45, cap_style="flat")).length >= 0.72 * length * g
            for _, other, other_axis in keep
        ):
            keep.append((p.tolist(), line, axis))
    return [p for p, _, _ in keep]


def check(uid):
    cv2.setNumThreads(1)
    im, roof, g, b, native = panel.inputs(uid)
    points = old.bench.later.points(uid, b, g, register=panel.LATE)
    judge = survey.Judge(points, g)
    small = old.model.earlier.fold_retrace.extract(im, roof, g)[0]
    full = old.model.Aerial(im, roof, g, native).lines / g
    refs = survey.references(np.concatenate([small, full]), judge)
    photo = observations()
    chain = np.asarray(photo["chains"].get(uid, []), float) * im.width / 100 - 0.5
    joins = []
    for a, b in pairwise(chain):
        join = gables.blind_join(a * g, b * g, points)
        join["edge"] = (np.asarray(join["edge"]) / g).tolist()
        join["ridges"] = [a.tolist(), b.tolist()]
        joins.append(join)
        if join["verified"]:
            refs["ridge"].extend(join["ridges"])
    checks = []
    for line in photo["valleyCandidates"].get(uid, []):
        p = np.asarray(line) * im.width / 100 - 0.5
        normals = geometry.perpendicular(geometry.unit(p)[0])
        verified = any(judge.profile(p * g + shift * normals) == 3 for shift in (0, -0.2, 0.2))
        checks.append(dict(points=p.tolist(), verified=verified))
        if verified:
            refs["valley"].append(p.tolist())
    refs = {kind: merge(v, g) for kind, v in refs.items()}
    return dict(
        id=uid, laterReturns=len(points), g=g, refs=refs, physicalJoins=joins, visualValleys=checks
    )


def freeze(workers=6):
    from .evaluate_gable_valley_roofs import SEAL

    identity = dict(
        roster=panel.src.digest(panel.MANIFEST),
        pictures=panel.src.digest(OBSERVATIONS),
        late=panel.src.digest(panel.LATE),
        drawingSeal=panel.src.digest(SEAL),
        verifier=panel.src.digest(__file__),
        gableVerification=panel.src.digest(gables.__file__),
        profileJudge=panel.src.digest(survey.__file__),
    )
    if REGISTER.exists():
        if old.bench.read(REGISTER) != {**identity, "references": panel.src.digest(REFERENCES)}:
            raise ValueError("Independent scoring data or rules changed")
        return
    with ProcessPoolExecutor(workers) as pool:
        refs = list(pool.map(check, sorted(panel.roster()[1]), chunksize=2))
    compressed(REFERENCES, refs)
    atomic_json(REGISTER, {**identity, "references": panel.src.digest(REFERENCES)})
    print(len(refs), "roofs verified without opening the predictions", flush=True)
