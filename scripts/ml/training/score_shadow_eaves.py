"""Review frozen predictions against the highest connected surveyed roof and its folds."""

import base64
import gzip
import json
from collections import defaultdict

import cv2
import numpy as np
from shapely.geometry import Polygon

from . import evaluate_shadow_eaves as trial
from . import score_layered_pitches as last
from .evaluate_shadow_eaves import OUT, SEAL, SOURCE, compact, digest, previous, read, write
from .shadow_eave_reference import surface

judge = last.judge


def review(c):
    folder = last.photo(c).parent
    a = read(folder / "answers.json")[c["id"]]
    g = c["g"]
    levels = surface(a["mesh"], a["pixelOrigin"], g)
    ref = levels[0][2]
    if ref.geom_type != "Polygon":
        raise ValueError("Multipart upper level requires review")
    refs, _, _, _ = judge.surveyed(c, folder)

    def compare(arm):
        p = Polygon(c["beforeRing"] if arm == "before" else c["fittedRing"])
        result = dict(
            iou=p.intersection(ref).area / p.union(ref).area,
            outsideM2=p.difference(ref).area * g * g,
            missingM2=ref.difference(p).area * g * g,
        )
        for role in ("ridge", "hip", "valley"):
            lines = judge.metric_lines([v for v in c[arm]["lines"] if v["kind"] == role], g)
            score = judge.measure(refs[role], lines)
            result[role] = dict(
                marks=score["marked"],
                matches=len(score["matches"]),
                false=score["drawn"] - len(score["matches"]),
                coveredM=score["coveredM"],
                markedM=score["markedM"],
            )
        return result

    return dict(
        levels=[dict(low=z, high=h, areaM2=p.area * g * g) for h, z, p in levels],
        outline=list(ref.exterior.coords)[:-1],
        folds=(np.array(refs["ridge"] + refs["hip"]) / g).tolist(),
        before=compare("before"),
        after=compare("after"),
    )


def compare(c, record, signed):
    uid = c["id"]
    path = previous.PRED / (uid + ".json")
    if digest(path) != record["prior"]:
        raise ValueError("Prior changed")
    pred = read(path)
    c["beforeRing"] = c.get("fittedRing") or c["eave"]["ring"]
    h = None
    if record.get("proposal"):
        file = OUT / "proposals" / (uid + ".json")
        if digest(file) != record["proposal"]:
            raise ValueError("Drawing changed")
        z = read(file)
        if z["source"] != c["sha"] or compact(z["before"]) != pred["after"]:
            raise ValueError("Input changed")
        h = z["after"]
        c["separation"] = h["shadowEave"]
        c["fittedRing"] = h["eaveKeypoints"]["ring"]
        c["info"] = dict(alignment=h.get("planeIntersections", {}).get("alignment"))
    c = previous.study.historical(
        c,
        dict(
            g=c["g"],
            sha=pred["sha"],
            before=pred["after"],
            after=compact(h) if h else pred["after"],
        ),
        signed,
    )
    for key in (
        "lighting",
        "native",
        "nativeRoute",
        "layer",
        "foldAudit",
        "retained",
        "side",
        "gaps",
        "alternateLine",
        "roleReviews",
        "candidateAudit",
    ):
        c.pop(key, None)
    c.update(
        changes=([dict(id="main", kind="main roof", points=c["fittedRing"])] if h else []),
        suggestions=[],
        roleReviews={},
        lightTest={key: record.get(key, False) for key in ("dark", "contrast")},
        oldReturns=pred["returns"],
        recovered=[],
        lost=[],
        withNomination=dict(score=c["after"]["score"]),
    )
    if h and c["group"] == "survey":
        c["roofCheck"] = review(c)
    return c


def render(cases):
    template = (OUT.parent / "wider-valley-validation/review.html").read_text()
    picks = []
    photos = {}
    selected = previous.study.PROTECT
    for c in cases:
        if not (
            c.get("separation")
            or c["id"] in selected
            or c["id"].startswith(("ID_E2ACC819-", "ID_863FAE22-"))
        ):
            continue
        path = last.photo(c)
        if digest(path) != c["sha"]:
            raise ValueError("Changed photo")
        photos[c["id"]] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        c["lighting"] = last.layer(c, cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        picks.append(c)
    blob = json.dumps(
        dict(model="shadoweaves", cases=picks, photos=photos),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    if template.count("const embedded = null;") != 1:
        raise ValueError("Check review template")
    (OUT / "review.html").write_text(
        template.replace("const embedded = null;", "const embedded = " + blob + ";")
    )
    return len(picks)


def main():
    seal = read(SEAL)
    if (
        seal["version"] != trial.version()
        or digest(SOURCE) != read(previous.OUT / "comparison.json")["casesSha256"]
    ):
        raise ValueError("Rebuild or check reference")
    signed = judge.local_answers()
    with gzip.open(SOURCE) as f:
        cases = [compare(c, seal["roofs"][c["id"]], signed) for c in map(json.loads, f)]
    if {r["id"] for r in cases} != set(seal["roofs"]):
        raise ValueError("Incomplete comparison")
    groups = defaultdict(list)
    for c in cases:
        groups[c["batch"]].append(c)
        if c["group"] == "signed-fold-test":
            groups["registered"].append({**c, **c.get("aligned", {})})
        for key, value in c["lightTest"].items():
            if value:
                groups[key].append(c)
    count = render(cases)
    archive = OUT / "cases.jsonl.gz"
    archive.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for c in cases
            ).encode(),
            mtime=0,
        )
    )
    judge.write_register(cases, destination=OUT, mode="shadoweaves")
    report = dict(
        total=len(cases),
        embedded=count,
        casesSha256=digest(archive),
        predictions=digest(SEAL),
        groups={k: previous.study.aggregate(v) for k, v in groups.items()},
        changed={c["id"]: c.get("roofCheck") for c in cases if c["changes"]},
    )
    write(OUT / "comparison.json", report)
    print(
        len(cases), "comparisons", len(report["changed"]), "changed", count, "embedded", flush=True
    )


if __name__ == "__main__":
    main()
