"""Compare flagged eave runs with the local references after storing every read."""

from pathlib import Path

import cv2
from shapely import Polygon
from shapely.affinity import translate

from .score_eave_routing import grade
from .strip_eave_routing import OUT, digest, probe, read, run, save


def main():
    if run.signature() != read(run.LOCK):
        raise ValueError("Different registration")
    prior = read(OUT / "strips.json")
    if digest(Path(probe.__file__)) != prior["probe"]:
        raise ValueError("Different probe")
    windows = read(OUT / "extent-inputs.json")["windows"]
    parent = run.local.parts.PREV
    frames = read(parent / "predictions.json")["rows"]
    rows = read(run.INPUT)["local"]
    flags = {}
    for a in rows:
        k = a["code"]
        frame = frames[k]["frame"]
        path = parent / frame["src"]
        if digest(path) != frame["chipSha256"]:
            raise ValueError("Changed capture")
        q = Polygon(a["before"], a["holes"])
        flags[k] = probe.continuation(q, cv2.imread(str(path))[:, :, ::-1], a["g"])
    save(
        OUT / "native-strips.json",
        dict(inputs=digest(OUT / "strips.json"), source=digest(Path(__file__)), flags=flags),
    )
    label_file = run.local.FOLDER / "local-labels.json"
    if digest(label_file) != read(OUT / "report.json")["localLabels"]:
        raise ValueError("Changed reference")
    labels = {r["id"]: r for r in read(label_file)}
    scores = []
    for a in rows:
        k = a["code"]
        ref = labels[k]
        truth = translate(Polygon(ref["ring"], ref["holes"]), *a["origin"])
        q = Polygon(a["before"], a["holes"])
        pad = (windows.get(k) or {}).get("pad", 0)
        wide = prior["observations"].get(k, {}).get("flags", [])
        for group, areas, delta in (("original", flags[k], 0), ("wide", wide, pad)):
            for strip in areas:
                patch = translate(Polygon(strip["strip"]), -delta, -delta)
                g = a["g"]
                scores.append(
                    dict(
                        code=k,
                        group=ref["group"],
                        view=group,
                        supportedM2=round(patch.intersection(truth).area * g * g, 3),
                        excessM2=round(patch.difference(truth).area * g * g, 3),
                        hypothetical=grade(q, q.union(patch), truth, g),
                    )
                )
    save(
        OUT / "strip-score.json",
        dict(
            applied=False,
            source=digest(OUT / "native-strips.json"),
            labels=digest(label_file),
            checked=len(flags),
            rows=scores,
        ),
    )
    print(scores)


if __name__ == "__main__":
    main()
