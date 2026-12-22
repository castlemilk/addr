"""Durable, native-resolution, training-only corpus. Region proposals are distinct from approved edges."""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon, box
from shapely.affinity import translate
from shapely.geometry import shape

from .capture_landmark_eaves import OUT, WORK, digest, read, verify
from .train_landmark_eaves import DIR, FIT, seal

PACK = DIR / "corpus"
INDEX = OUT / "corpus.json"


def portable(src, key):
    if digest(src) != key:
        raise ValueError("Photo changed")
    file = PACK / "images" / (key + ".png")
    if not file.exists():
        with file.open("xb") as w, Path(src).open("rb") as f:
            shutil.copyfileobj(f, w)
    if digest(file) != key:
        raise ValueError(file)
    return "images/" + file.name


def split(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def main():
    verify()
    (PACK / "images").mkdir(exist_ok=True, parents=True)
    fit = read(FIT)
    old = OUT.parent / "local-returns"
    prior = read(old / "annotations.json")["rows"]
    sites = read(old / "split.json")["rows"]
    fixed = read(WORK.parent / "roof-decoder/catalog.json")
    catalog = read(WORK / "catalog.json")
    hold = {r["sha"] for r in (*catalog.values(), *sites.values()) if r["role"] != "train"}
    hold.update(r["sha"] for r in fixed)
    tests = [[*r["origin"], r["origin"][0] + r["w"], r["origin"][1] + r["h"]] for r in fixed]
    labels = read(OUT / "annotations.json")["rows"]
    wider = read(OUT / "parts.json")
    examples = []
    train = []
    surface = []
    for r in labels:
        k = r["id"]
        if r["role"] != "train" or r["sha"] in hold:
            raise ValueError(k)
        loc = k.startswith("V")
        if loc and any(split(sites[r["key"]]["bounds"], b) for b in tests):
            raise ValueError("Overlapping capture " + k)
        rel = portable(r["photo"], r["sha"])
        with Image.open(PACK / rel) as im:
            size = im.size
            frame = box(0, 0, *size)
        item = dict(
            r,
            photo=rel,
            size=size,
            region="Mooroolbark" if loc else "Canberra",
            wholeEligible=False,
        )
        seg = []
        for i in r["used"]:
            ref = k + "/" + str(i)
            if ref not in fit["ids"]:
                raise ValueError(ref)
            a, b = r["points"][i], r["points"][(i + 1) % len(r["points"])]
            seg.append(dict(ref=ref, a=a, b=b))
        if seg:
            train.append(dict(id=k, photo=rel, g=r["g"], edges=seg))
        if k in wider:
            z = wider[k]
            outlines = []
            for i, poly in enumerate(z["parts"]):
                p = translate(Polygon(poly), *z["frame"])
                if not p.is_valid or not frame.covers(p):
                    raise ValueError(k)
                if any(
                    w["source"] == r["key"]
                    and w.get("full")
                    and shape(w["full"]).intersection(p).area > 5
                    for w in prior.values()
                ):
                    raise ValueError("Previous target")
                ambiguous = bool(
                    i
                    and any(
                        w["id"] != k
                        and w["sha"] == r["sha"]
                        and w["points"]
                        and Polygon(w["points"]).distance(p) < 1.5
                        for w in labels
                    )
                )
                tag = "primary" if not i else "shared contact" if ambiguous else "adjacent cover"
                outlines.append(
                    dict(
                        role=tag,
                        points=np.array(p.exterior.coords)[:-1].tolist(),
                        areaM2=round(p.area * r["g"] ** 2, 2),
                    )
                )
            item["detail"] = dict(confidence=z["confidence"], parts=outlines, note=z["note"])
            if z["confidence"] == "high" and not any(
                t["role"] == "shared contact" for t in outlines
            ):
                surface.append(dict(id=k, photo=rel, g=r["g"], parts=outlines))
        examples.append(item)
    if len(train) != 60 or sum(len(r["edges"]) for r in train) != 267:
        raise ValueError("Training totals")
    meta = dict(
        authority="Assistant photo readings. No human status. Training partition only.",
        coordinates="Native pixels in full image from upper left, x right and y down. g is metres per pixel.",
        roles="Use edges.json for edge supervision. Use surfaces.json only for separate visible parts. Ownership and heights are unknown. Never union adjoining parts or train on provisional whole rings.",
        revision=1,
    )
    seal(PACK / "edges.json", dict(**meta, rows=train))
    seal(PACK / "surfaces.json", dict(**meta, rows=surface))
    seal(PACK / "review.json", dict(**meta, rows=examples))
    files = {
        str(p.relative_to(PACK)): digest(p)
        for p in sorted(PACK.rglob("*"))
        if p.is_file() and p.name != "index.json"
    }
    manifest = dict(
        **meta,
        sources=len(set(r["sha"] for r in examples)),
        inspected=len(examples),
        used=len(train),
        newEdges=267,
        wider=len(wider),
        highConfidenceParts=[t["id"] for t in surface],
        files=files,
    )
    seal(PACK / "index.json", manifest)
    seal(INDEX, dict(path=str(PACK), manifest=digest(PACK / "index.json"), **manifest))
    print(len(train), len(surface), len(files), [t["id"] for t in surface])
    print(
        [
            (r["id"], part["role"])
            for r in examples
            for part in r.get("detail", {}).get("parts", [])
            if part["role"] == "shared contact"
        ]
    )


if __name__ == "__main__":
    main()
