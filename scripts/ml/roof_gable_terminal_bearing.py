"""Keep the bearing of the final ridge fragment when it is supported all the way to the step."""

import json

import numpy as np

from . import roof_endpoint_completion as endpoints

VERSION = "surveyed-endpoint-completion-v25.1"
REGISTRATION = endpoints.REGISTRATION.with_name(VERSION + ".json")


def layer(frame, source):
    lines = {r["id"]: r for r in source["lines"]}
    apexes = source["apexes"]
    joins = list(source["gableAbutments"])
    edits = []
    for change in source["endpointCompletionEdits"]:
        if change["method"] != "gable_step":
            edits.append(change)
            continue
        edge = np.asarray(change["edge"]) * frame.g
        geometry = []
        improvements = []
        rows = []
        for k, row in enumerate(change["lines"]):
            adjusted = np.asarray(row["after"]["points"]) * frame.g
            first = np.asarray(row["before"]["points"]) * frame.g
            tip = int(np.argmin(np.linalg.norm(adjusted - edge[k], axis=1)))
            projected = endpoints.intersection(first, edge)
            revised = adjusted.copy()
            if projected is not None and 0.075 <= np.linalg.norm(projected - edge[k]) <= 0.65:
                revised[tip] = projected
                before = frame.score(adjusted, "ridge")
                after = frame.score(revised, "ridge")
                light_before = endpoints.contrast(frame, adjusted)
                light_after = endpoints.contrast(frame, revised)
                if (
                    after >= frame.weights["ridge"]["threshold"]
                    and after > before + 0.015
                    and light_after >= max(8.0, 1.05 * light_before)
                ):
                    improvements.append(
                        dict(
                            ridge=row["after"]["id"],
                            firstPoint=row["after"]["points"][tip],
                            score=[round(before, 4), round(after, 4)],
                            contrast=[round(light_before, 2), round(light_after, 2)],
                        )
                    )
                else:
                    revised = adjusted
            geometry.append((row["after"]["id"], tip, revised[tip]))
            rows.append(row)
        adjusted_apexes = (
            endpoints.publish(frame, lines, apexes, dict(ends=geometry, removed=[]))
            if improvements
            else None
        )
        if adjusted_apexes is None:
            edits.append(change)
            continue
        apexes = adjusted_apexes
        edge = [lines[key]["points"][tip] for key, tip, _ in geometry]
        joins = [
            {**j, "visibleJoinPoints": edge} if j["visibleJoinPoints"] == change["edge"] else j
            for j in joins
        ]
        edits.append(
            {
                **change,
                "edge": edge,
                "evidence": {**change["evidence"], "terminalBearing": improvements},
                "lines": [{**row, "after": lines[row["after"]["id"]]} for row in rows],
            }
        )
    return {
        **source,
        "apexes": apexes,
        "lines": list(lines.values()),
        "gableAbutments": joins,
        "endpointCompletionEdits": edits,
    }


def apply(photo, roof, g, graph, xyz=None, original=None):
    sha = endpoints.parent.weighted.file_hash
    card = json.loads(REGISTRATION.read_bytes())
    if (
        graph["version"] != endpoints.VERSION
        or graph["checkpointSha256"] != sha(endpoints.REGISTRATION)
        or card["parent"] != graph["checkpointSha256"]
        or card["code"] != sha(__file__)
    ):
        raise ValueError("Gable terminal bearing requires the frozen endpoint checkpoint")
    tiers = (graph, graph["reviewCrests"])
    changed = graph
    if (
        xyz is not None
        and len(xyz)
        and original is not None
        and any(ed["method"] == "gable_step" for t in tiers for ed in t["endpointCompletionEdits"])
    ):
        weights = endpoints.load_weights(
            endpoints.REGISTRATION.read_bytes(),
            endpoints.REGISTRATION.with_name("surveyed-endpoint-weights-v25.json").read_bytes(),
        )
        frame = endpoints.Evidence(photo, roof, g, xyz, original, weights)
        changed = {**layer(frame, graph), "reviewCrests": layer(frame, graph["reviewCrests"])}
    return {**changed, "version": VERSION, "checkpointSha256": sha(REGISTRATION)}
