"""Package only the edges used by the detail experiment. Keep assessment data out."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np

from .roof_redraw import OUT, WORK, digest, photo_path, read
from .train_redrawn_eaves import WEIGHTS, partition


def build():
    current = read(OUT / "current.json")
    fit = read(OUT / "detail/ranker.json")
    assert current["experiment"] == digest(OUT / "detail/ranker.json")
    permitted = partition(current["cases"])
    cases = []
    path = WORK / "vicmap-eaves-weak.zip"
    with ZipFile(path.with_suffix(".tmp"), "w") as z:
        for r in current["cases"]:
            if not r["fitEdges"]:
                continue
            k = r["id"]
            if (
                permitted[k] != "fit"
                or r["referenceSeen"]
                or r["humanReviewed"]
                or r["trainingEligible"]
                or not r["reviewOnly"]
            ):
                raise ValueError("Protected roof")
            if fit["used"].get(k) != r["fitEdges"]:
                raise ValueError("Changed selection")
            src = photo_path(r["store"]) / (k + ".png")
            if digest(src) != r["sha256"]:
                raise ValueError("Photo drift")
            im = "vicmap/" + src.name
            z.write(src, im)
            a = r["annotations"][0]
            samples = []
            for v in r["fitEdges"]:
                i = v["edge"]
                p = a["ring"]
                ab = [p[i], p[(i + 1) % len(p)]]
                if np.min(ab) < 0 or (np.array(ab) >= r["size"]).any():
                    raise ValueError("Out-of-frame segment")
                e = a["edges"][i]
                if v["weight"] != WEIGHTS[e["confidence"]] or v["weight"] <= 0:
                    raise ValueError("Bad weight")
                samples.append(
                    dict(points=ab, confidence=e["confidence"], weight=v["weight"], edge=i)
                )
            cases.append(
                dict(
                    id=k,
                    photo=im,
                    sha256=r["sha256"],
                    bounds=r["bounds"],
                    metresPerPixel=r["g"],
                    edges=samples,
                )
            )
        if set(fit["used"]) != {r["id"] for r in cases}:
            raise ValueError("Incomplete fit")
        z.writestr(
            "segments.json",
            json.dumps(
                dict(
                    source="Vicmap",
                    purpose="Offline assistant supervision only",
                    humanReviewed=False,
                    trainingEligible=False,
                    coordinates="Original PNG pixels from top left, x right and y down. Only the listed segments are examples. All other pixels and edges are unknown.",
                    experiment=current["experiment"],
                    cases=cases,
                ),
                indent=2,
            ),
        )
    with ZipFile(path.with_suffix(".tmp")) as z:
        assert z.testzip() is None
        for r in json.loads(z.read("segments.json"))["cases"]:
            assert hashlib.sha256(z.read(r["photo"])).hexdigest() == r["sha256"]
    path.with_suffix(".tmp").replace(path)
    print(path, len(cases), sum(len(r["edges"]) for r in cases), digest(path))


if __name__ == "__main__":
    build()
