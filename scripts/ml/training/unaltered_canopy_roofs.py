"""Enroll additional untouched roofs with a visible crown crossing the mapped eave."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import canopy_endpoint_roofs as roster


def crossing_fraction(photo, roof, g):
    rgb = np.asarray(photo.convert("RGB"), np.float32) / 255
    r, gr, b = rgb.transpose(2, 0, 1)
    green = (gr > 1.055 * r + 0.012) & (gr > 1.055 * b + 0.013)
    green = (cv2.blur(green.astype(np.float32), (3, 3)) > 0.55).astype(np.uint8)
    mask = np.zeros(green.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(roof.exterior.coords).astype(np.int32)], 1)
    for hole in roof.interiors:
        cv2.fillPoly(mask, [np.rint(hole.coords).astype(np.int32)], 0)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * g
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) * g
    n, parts = cv2.connectedComponents(green)
    rim = (inside > 0) & (inside < 1.0)
    rich = np.bincount(parts[(inside > 0.75) & (inside < 3.0)], minlength=n) * g * g
    beyond = np.bincount(parts[(outside > 0.55) & (outside < 3.0)], minlength=n) * g * g
    crown = (rich > 0.28) & (beyond > 0.60)
    crown[0] = False
    return float((crown[parts] & rim).sum() / max(1, rim.sum()))


def enroll():
    reg = roster.known("enrollment.json")
    known = [v for part in reg.values() for v in part] + roster.known(
        "confirmation/enrollment.json"
    )
    known += roster.old.read(
        roster.cases.bound(roster.cases.PARENT, "paired-end/exposed-end-controls.json")
    )["photos"]
    known += roster.old.read(roster.OUT / "fresh-roofs.json")
    ids, chips = {r["id"] for r in known}, {r["chip"] for r in known}
    banned = {r["cell"] for key in ("train", "dev") for r in reg[key]}
    jobs = []
    for row in roster.cases.corpus.records(roster.cases.corpus.SURVEY / "test.jsonl"):
        r = roster.old.roofs.sources.survey_row(row)
        if (
            r["source"] != "Swiss roof survey"
            or r["spatialGroup"] in banned
            or r["id"] in ids
            or r["image"]["sha256"] in chips
            or not roster.old.roofs.sources.viable(r)
        ):
            continue
        im, shape, g = roster.old.fit.field.photo_roof("ch-canopy-natural", r)
        fraction = crossing_fraction(im, shape, g)
        if fraction >= 0.025:
            jobs.append((r, fraction))
            ids.add(r["id"])
            chips.add(r["image"]["sha256"])
    jobs.sort(key=lambda z: roster.old.trials.seed("unaltered-crown-test/" + z[0]["id"]))
    jobs = jobs[:120]
    enrollment = [
        dict(id=r["id"], chip=r["image"]["sha256"], cell=r["spatialGroup"], eaveFoliageFraction=v)
        for r, v in jobs
    ]
    dest = roster.OUT / "canopy-roofs.json"
    if dest.exists() and roster.old.read(dest) != enrollment:
        raise ValueError("Natural crown enrollment changed")
    roster.old.corpus.save(dest, enrollment)
    return [("ch-canopy-natural", r) for r, _ in jobs]


def prepare():
    jobs = enroll()
    print("Registered native crown crossings", len(jobs), flush=True)
    roster.old.roofs.source.vectors.make_maps(jobs)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(roster.old.fit.prepared, jobs, chunksize=2))
    with ProcessPoolExecutor(5) as pool:
        baselines = list(pool.map(roster.baseline, jobs, chunksize=2))
    roster.old.corpus.jsonl(roster.WORK / "natural-canopy-baseline.jsonl", baselines)
    print("Sealed prior for natural crowns", len(baselines), flush=True)


if __name__ == "__main__":
    prepare()
