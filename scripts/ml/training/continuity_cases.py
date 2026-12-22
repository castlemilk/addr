"""Native aerials and independently measured fold types in fixed training and evaluation geography."""

import json

import numpy as np

from .. import fold_retrace
from .. import roof_line_continuity as model
from . import confirm_crest_edits as confirm
from . import reserve_line_continuity as reservation
from . import valley_trace_regions as benchmark
from .heldout_valley_roofs import surveyed_valleys
from .prepare_roof_crests import bern_sets, roof_cases, surveyed_crests
from .train_valley_junctions import registered_roofs


def cases(job):
    key, group = job
    if group.endswith("bern"):
        if group == "independent-bern":
            folder = reservation.DIRECTORY
            spec = json.loads(reservation.MANIFEST.read_bytes())["tiles"][key]
        elif group == "sealed-bern":
            folder = confirm.source.WORK / "verification-bern"
            spec = json.loads(confirm.source.SEALED_SWISS.read_bytes())["tiles"][key]
        elif group == "v7-bern":
            folder = benchmark.WORK / "bern"
            spec = json.loads(benchmark.SWISS.read_bytes())["tiles"][key]
        else:
            folder, spec = bern_sets()[key]
        for uid, photo, roof, g, off, tri in registered_roofs(folder, key, spec):
            labels = surveyed_crests(tri)
            labels["valley"] = surveyed_valleys(tri)
            truth = {}
            for k in model.KINDS:
                xy = np.array(labels[k], float).reshape(-1, 2)
                xy[:, 1] = 1000 - xy[:, 1]
                truth[k] = (xy / g - 0.5 + off).reshape(-1, 2, 2).tolist()
            yield str(uid), photo, roof, g, truth, None
    else:
        if group == "sealed-nz":
            iterator = confirm.cases("Christchurch", key)
        else:
            iterator = (
                (uid, photo, roof, g, truth, c)
                for uid, photo, roof, g, truth, _, c in roof_cases(job)
            )
        for uid, photo, roof, g, truth, classify in iterator:
            lines, _ = fold_retrace.extract(photo, roof, g)
            kinds = classify(lines)
            yield (
                str(uid),
                photo,
                roof,
                g,
                {**truth, "valley": lines[kinds == 3].tolist()},
                classify,
            )
