"""Generate partial-width proposals on the preceding frozen outline trials."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import area, from_wkt, intersection, polygons

from .. import roof_lower_sections as roof
from ..roof_level_support import segments
from . import section_evidence
from .predict_shadow_eaves import digest, image, read, write
from .train_attached_sections import GROUPS, roster, split_check
from .train_attached_sections import OUT as PREVIOUS
from .train_attached_sections import WORK as SOURCE

OUT = PREVIOUS / "lower"
WORK = SOURCE / "lower"


def photos(splits):
    WORK.mkdir(parents=True, exist_ok=True)
    for k in GROUPS:
        existing = {
            r["uid"] for r in read(SOURCE / (k + ".json"))["items"] if r["kind"] == "intact"
        }
        data = {
            r["input"]["id"]: dict(**r["input"]["image"], tile=r["input"]["tile"])
            for _, r in roster(k)
            if r["input"]["id"] in existing
        }
        if data.keys() != existing:
            raise ValueError("Changed inputs")
        write(WORK / (k + "-images.json"), dict(ids=splits[k], photos=data))


def files(group):
    return dict(
        photos=digest(WORK / (group + "-images.json")),
        base=digest(SOURCE / (group + ".json")),
        source=digest(Path(roof.__file__)),
        code=digest(Path(__file__)),
        profiles=digest(Path(section_evidence.__file__)),
    )


def jobs(group):
    manifest = read(WORK / (group + "-images.json"))
    source = read(SOURCE / (group + ".json"))
    if source["ids"] != manifest["ids"]:
        raise ValueError("Cohort mismatch")
    photo = manifest["photos"]
    groups = defaultdict(list)
    for i, r in enumerate(source["items"]):
        if r["kind"] in ("level", "intact"):
            groups[r["uid"]].append((str(i), r["kind"], r["g"], r["start"]))
    for uid, rows in groups.items():
        yield uid, photo[uid], rows


def collect(job):
    uid, source, rows = job
    cv2.setNumThreads(1)
    rgb = np.asarray(image(dict(id=uid, image=source)))
    lines = segments(rgb, rows[0][2])
    items = []
    arrays = []
    for key, kind, g, wkt in rows:
        p = from_wkt(wkt)
        offers = roof.offers(p, rgb, g, lines)
        if offers:
            arrays.append(roof.features(rgb, g, offers, lines))
        items.append(
            dict(
                key=key,
                uid=uid,
                kind=kind,
                count=len(offers),
                edges=[c[0] for c in offers],
                q=[c[1].tolist() for c in offers],
            )
        )
    return items, arrays


def prepare():
    splits = split_check()
    photos(splits)
    with ProcessPoolExecutor(5) as pool:
        for group in GROUPS:
            path = WORK / (group + ".json")
            matrix = WORK / (group + ".npy")
            sources = files(group)
            if (
                path.exists()
                and matrix.exists()
                and read(path)["bindings"] == sources
                and read(path)["data"] == digest(matrix)
            ):
                continue
            rows = []
            xs = []
            for n, (items, features) in enumerate(pool.map(collect, jobs(group), chunksize=16)):
                rows.extend(items)
                xs.extend(features)
                if n % 2000 == 1999:
                    print(group, n + 1)
            X = np.vstack(xs)
            if len(X) != sum(r["count"] for r in rows) or not np.isfinite(X).all():
                raise ValueError("Invalid proposed sections")
            np.save(matrix, X)
            write(path, dict(bindings=sources, rows=rows, data=digest(matrix), ids=splits[group]))
            print(group, Counter(r["kind"] for r in rows), X.shape)


def load(group):
    pack = read(WORK / (group + ".json"))
    matrix = WORK / (group + ".npy")
    if pack["bindings"] != files(group) or pack["data"] != digest(matrix):
        raise ValueError("Stale candidates")
    return pack["rows"], np.load(matrix, mmap_mode="r")


def labels(group, rows):
    """Only the learner and judge call this, never the predictor."""
    originals = read(SOURCE / (group + ".json"))["items"]
    y = []
    for r in rows:
        ref = originals[int(r["key"])]
        if r["uid"] != ref["uid"] or r["kind"] != ref["kind"]:
            raise ValueError("Reference mismatch")
        if not r["count"]:
            continue
        if r["kind"] == "intact":
            y.append(np.zeros((r["count"], 2)))
        else:
            missing = from_wkt(ref["reference"]).difference(from_wkt(ref["start"]))
            candidates = polygons(r["q"])
            hit = area(intersection(candidates, missing))
            y.append(np.column_stack([hit / area(candidates), hit / missing.area]))
    return np.vstack(y)


if __name__ == "__main__":
    prepare()
