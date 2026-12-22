"""Replay the same shortlist on each split. Write one record per input, including abstentions."""

from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkt

from .. import roof_contact_features as contact
from .. import roof_section_detector as before
from .replay_lower_sections import local_images
from .section_contact_data import (
    CACHE,
    OUT,
    SCALE,
    SPLITS,
    WORK,
    digest,
    inputs,
    manifest,
    read,
    write,
)
from .section_rank_data import TESTS, tables


def collect_row(group, uid, tile, key, p, edges, q, x, a, rgb, g, others, baseline):
    prior = baseline["accepted"]
    top = baseline["top"]
    result = dict(
        group=group,
        key=key,
        tile=tile,
        uid=uid,
        g=g,
        p=p.wkt,
        prior=prior,
        reason=baseline["decision"],
        j=None,
        count=len(q),
        edge=None,
        ring=None,
        clearance=0.0,
    )
    if not top:
        return result, None
    j = top[0]
    piece = Polygon(q[j])
    nearest = min((piece.distance(b) * g for b in others), default=1000.0)
    if nearest <= 0.25:
        raise ValueError("Unsafe contact")
    result.update(j=j, ring=q[j], edge=edges[j], clearance=nearest)
    features = contact.row(p, q, a, x, j, g, rgb[j], others)
    return result, features


def new_rows(group, models):
    info = read(WORK / (group + "-votes.json"))
    if info["source"] != digest(WORK / (group + ".json")) or info["model"] != digest(
        OUT / "scale.json"
    ):
        raise ValueError("Mismatched predictions")
    for t, checks, *_ in manifest(group):
        samples, other, x = inputs(t, checks)
        data = WORK / (t + "-a.npy")
        chips = WORK / "chips" / (t + ".npy")
        if (
            digest(data) != info["files"][t]
            or digest(chips) != read(chips.with_suffix(".json"))["sha"]
        ):
            raise ValueError("Vote or crop mismatch")
        a = np.load(data)
        rgb = np.load(chips, mmap_mode="r")
        start = 0
        for i, r in enumerate(samples):
            neighbours = other[r["uid"]]
            n = len(r["q"])
            section = slice(start, start + n)
            p = from_wkt(r["p"])
            args = p, r["edges"], r["q"]
            _, base = before.evaluate(
                *args, a[section], x[section], SCALE, models, neighbours=neighbours
            )
            yield collect_row(
                group,
                r["uid"],
                t,
                i,
                *args,
                x[section],
                a[section],
                rgb[section],
                SCALE,
                neighbours,
                base,
            )
            start += n
        assert start == len(a) == len(x) == len(rgb)


def previous_rows(group):
    def cached(g):
        return before.select.votes(
            np.load(CACHE / (g + "-responses.npy")), np.load(CACHE / (g + "-colour.npy"))
        )

    a = cached(group)
    rgb = before.pixels.pixels.load(group)
    offset = 0
    if group == "local":
        parent = read(OUT / "predictions.json")["checks"]
        for r, (uid, _, p, _, pixels, g, neighbours) in zip(
            read(CACHE / "local.json"), local_images(), strict=True
        ):
            assert uid == r["uid"] and p.wkt == r["p"]
            lines = before.segments(pixels, g)
            cs = before.roof.offers(p, pixels, g, lines)
            n = r["count"]
            assert len(cs) == n
            x = before.roof.features(pixels, g, cs, lines) if n else np.empty((0, 332))
            sec = slice(offset, offset + n)
            yield collect_row(
                group,
                uid,
                group,
                uid,
                p,
                r["edges"],
                r["q"],
                x,
                a[sec],
                rgb[sec],
                g,
                neighbours,
                parent[uid],
            )
            offset += n
    else:
        pred = iter(read(OUT / "checked.json")["groups"][group])
        for t, rows, x, _, other in tables(group, context=True):
            i = 0
            for r in rows:
                item = next(pred)
                uid = r["uid"]
                assert item["uid"] == uid and item["key"] == r["key"]
                n = r["count"]
                sec = slice(offset, offset + n)
                yield collect_row(
                    group,
                    uid,
                    t,
                    r["key"],
                    from_wkt(r["p"]),
                    r["edges"],
                    r["q"],
                    x[i : i + n],
                    a[sec],
                    rgb[sec],
                    SCALE,
                    other[uid],
                    item,
                )
                offset += n
                i += n
        assert next(pred, None) is None
    assert offset == len(a) == len(rgb)


def pack(g, iterator):
    records = []
    features = []
    for r, vector in iterator:
        if vector is not None:
            r["position"] = len(features)
            features.append(vector)
        records.append(r)
    file = WORK / (g + "-contact.npy")
    z = np.vstack(features)
    if not np.isfinite(z).all():
        raise ValueError("Invalid evidence")
    np.save(file, z)
    write(
        WORK / (g + "-contact.json"),
        dict(
            rows=records,
            features=digest(file),
            architecture=digest(Path(contact.__file__)),
            source=digest(Path(__file__)),
            baseline=digest(OUT / "scale.json"),
        ),
    )
    print(g, len(records), len(features), sum(r["prior"] is not None for r in records))


def load(g):
    data = read(WORK / (g + "-contact.json"))
    file = WORK / (g + "-contact.npy")
    if (
        data["architecture"] != digest(Path(contact.__file__))
        or data["features"] != digest(file)
        or data["source"] != digest(Path(__file__))
        or data["baseline"] != digest(OUT / "scale.json")
    ):
        raise ValueError("Changed contact evidence")
    return data["rows"], np.load(file)


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    m = before.load()
    for group in sys.argv[1:] or (*SPLITS, *TESTS, "local", "wide"):
        pack(group, new_rows(group, m) if group in SPLITS else previous_rows(group))
