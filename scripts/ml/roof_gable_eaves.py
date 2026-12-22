"""End a recovered gable ridge at the visible eave when roof-level laser returns end there."""

import json

import numpy as np

from . import roof_gable_crest_alignment as parent

steps = parent.parent
base = steps.base
VERSION = "offset-gable-steps-v26.2"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")


def observed_eave(image, xyz, p):
    u, length = steps.unit(p)
    n = steps.normal(u)
    across = np.arange(-1.20, 1.21, 0.30)
    along = (xyz[:, :2] - p[1]) @ u
    side = (xyz[:, :2] - p[1]) @ n
    evidence = []
    for shift in np.arange(-min(1.65, 0.27 * length), -0.24, 0.075):
        tip = p[1] + shift * u
        band = tip + across[:, None] * n
        inside = image.sample(band - 0.20 * u)
        outside = image.sample(band + 0.20 * u)
        diff = inside - outside
        if not np.isfinite(diff).all():
            continue
        polarity = np.sign(np.median(diff))
        contrast = float(np.quantile(polarity * diff, 0.22))
        if contrast < 28 or np.mean(polarity * diff > 18) < 0.85:
            continue
        # Independently estimate the two heights beside the crest. They account
        # for pitch. A shadow or change of material retains returns on both faces.
        counts = []
        for sign in (-1, 1):
            strip = (sign * side >= 0.15) & (sign * side <= 1.05)
            centre = along - shift
            near = strip & (centre > -1.75) & (centre < -0.35)
            if near.sum() < 10:
                break
            roof_z = xyz[near, 2]
            med = np.median(roof_z)
            tolerance = max(0.20, 2.8 * np.median(abs(roof_z - med)))
            if tolerance > 0.48:
                break
            height = abs(xyz[:, 2] - med) <= tolerance
            after = strip & (centre > 0.58) & (centre < 1.75)
            support = int((near & height).sum())
            beyond = int((after & height).sum())
            if support < 9 or beyond > 0.20 * support:
                break
            counts.append([support, beyond])
        if len(counts) == 2:
            evidence.append(
                (
                    contrast,
                    tip,
                    dict(
                        shorterM=round(float(-shift), 3),
                        photoContrast=round(contrast, 2),
                        roofReturns=counts,
                    ),
                )
            )
    if not evidence:
        return None
    _, tip, proof = max(evidence, key=lambda item: item[0])
    return tip, proof


def layer(frame, src):
    lines = {r["id"]: r for r in src["lines"]}
    apexes = list(src["apexes"])
    edits = []
    audit = []
    protected = base.parent.weighted.pending(src)
    for edit in src.get("offsetGableEdits", []):
        additions = []
        for previous in edit["added"]:
            key = previous["id"]
            r = lines[key]
            if (
                key not in protected
                and not r.get("humanEdited")
                and not r.get("checked")
                and r.get("source") == "surveyedGableWing"
            ):
                p = np.asarray(r["points"]) * frame.g
                # The step endpoint remains paired with the adjacent roof. Only the
                # other, free end of this measured wing can stop at the eave.
                step = np.array(edit["edge"][edit["ridges"].index(key)]) * frame.g
                near = int(np.argmin(np.linalg.norm(p - step, axis=1)))
                cut = observed_eave(frame.image, frame.xyz, p[[near, 1 - near]])
                if cut:
                    tip, evidence = cut
                    result = base.publish(
                        frame, lines, apexes, dict(ends=[(key, 1 - near, tip)], removed=[])
                    )
                    if result is not None:
                        apexes = result
                        audit.append(
                            dict(
                                id=key,
                                oldEnd=r["points"][1 - near],
                                newEnd=lines[key]["points"][1 - near],
                                **evidence,
                            )
                        )
            additions.append(lines[key])
        edits.append({**edit, "added": additions})
    return {
        **src,
        "lines": list(lines.values()),
        "apexes": apexes,
        "offsetGableEdits": edits,
        "gableEaveEdits": audit,
    }


def apply(photo, roof, g, graph, xyz=None, original=None):
    digest = base.parent.weighted.file_hash
    card = json.loads(REGISTRATION.read_bytes())
    if (
        graph.get("version") != parent.VERSION
        or graph.get("checkpointSha256") != digest(parent.REGISTRATION)
        or card["parent"] != graph["checkpointSha256"]
        or card["code"] != digest(__file__)
    ):
        raise ValueError("Gable eave correction requires the registered crest alignment")
    if (
        xyz is not None
        and len(xyz)
        and original is not None
        and any(
            e["added"]
            for t in [graph, graph["reviewCrests"]]
            for e in t.get("offsetGableEdits", [])
        )
    ):
        frame = steps.Frame(
            photo, roof, g, xyz, original, json.loads(steps.WEIGHTS.read_bytes())["ridge"]
        )
        out = {**layer(frame, graph), "reviewCrests": layer(frame, graph["reviewCrests"])}
    else:
        out = {
            **graph,
            "gableEaveEdits": [],
            "reviewCrests": {**graph["reviewCrests"], "gableEaveEdits": []},
        }
    return {**out, "version": VERSION, "checkpointSha256": digest(REGISTRATION)}
